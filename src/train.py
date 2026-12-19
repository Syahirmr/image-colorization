"""AMP training loop with EMA/resume, FP16 export and comparison plotting."""
from __future__ import annotations

import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .color import AB_SCALE, lab_to_rgb
from .metrics import evaluate_loader


class ModelEMA:
    def __init__(self, model, decay: float = 0.999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / 2000))  # warm-up
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def export_fp16(state_dict: dict, path: str, meta: dict | None = None) -> float:
    sd = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in state_dict.items()}
    torch.save({"model": sd, **(meta or {})}, path)
    return os.path.getsize(path) / 1e6


@torch.no_grad()
def _val_loss(model, loader, loss_fn, dev, use_amp, max_batches=None):
    model.eval()
    tot, l1, n = 0.0, 0.0, 0
    for bi, (L, ab) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        L, ab = L.to(dev, non_blocking=True), ab.to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, enabled=use_amp):
            pred = model(L)
        tot += float(loss_fn(pred.float(), ab, L)) * L.shape[0]
        l1 += float(F.l1_loss(pred.float(), ab)) * L.shape[0]
        n += L.shape[0]
    return tot / max(n, 1), l1 / max(n, 1)


def train_model(model, loss_fn, loaders: dict, cfg, out_dir: str, prefix: str, model_name: str,
                device=None, max_batches: int | None = None) -> dict:
    """Train with AdamW + cosine + AMP + grad clip (+EMA). Resumes from `{prefix}_last.pt`.

    Outputs in out_dir: {prefix}_last.pt, {prefix}_best.pt, {prefix}_best_fp16.pt,
    {prefix}_history.json, {prefix}_test_metrics.json. Best = lowest val L1(ab).
    """
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(cfg.use_amp and dev.type == "cuda")
    model = model.to(dev)
    loss_fn = loss_fn.to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = ModelEMA(model, cfg.ema_decay) if cfg.use_ema else None
    p = lambda name: os.path.join(out_dir, f"{prefix}_{name}")  # noqa: E731
    start, best, history = 0, float("inf"), []

    if os.path.exists(p("last.pt")):
        ck = torch.load(p("last.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema") is not None:
            ema.module.load_state_dict(ck["ema"])
            ema.updates = ck.get("ema_updates", 0)
        start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        print(f"[{prefix}] resumed at epoch {start}")

    meta = {"model_name": model_name, "ab_scale": cfg.ab_scale}
    for ep in range(start, cfg.epochs):
        model.train()
        t0, run, nb = time.time(), 0.0, 0
        for bi, (L, ab) in enumerate(loaders["train"]):
            if max_batches is not None and bi >= max_batches:
                break
            L, ab = L.to(dev, non_blocking=True), ab.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                pred = model(L)
            loss = loss_fn(pred.float(), ab, L)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
            run += float(loss.detach())
            nb += 1
        sched.step()
        eval_model = ema.module if ema is not None else model
        vloss, vl1 = _val_loss(eval_model, loaders["val"], loss_fn, dev, use_amp, max_batches)
        rec = {"epoch": ep + 1, "train_loss": run / max(nb, 1), "val_loss": vloss, "val_l1_ab": vl1,
               "lr": opt.param_groups[0]["lr"], "time_s": time.time() - t0}
        history.append(rec)
        print(f"[{prefix}] ep {ep + 1}/{cfg.epochs} train {rec['train_loss']:.4f} "
              f"val {vloss:.4f} l1ab {vl1:.4f} ({rec['time_s']:.0f}s)")
        if vl1 < best:
            best = vl1
            torch.save({"model": eval_model.state_dict(), "epoch": ep + 1, "val_l1_ab": vl1, **meta}, p("best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "ema": ema.module.state_dict() if ema else None,
                    "ema_updates": ema.updates if ema else 0, "epoch": ep, "best": best,
                    "history": history}, p("last.pt"))
        with open(p("history.json"), "w") as f:
            json.dump(history, f, indent=2)

    # final: reload best, export FP16, evaluate on test
    ck = torch.load(p("best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    mb = export_fp16(ck["model"], p("best_fp16.pt"), meta)
    print(f"[{prefix}] FP16 export {mb:.1f} MB")
    result = {"history": history, "best_val_l1_ab": best, "fp16_mb": mb}
    if "test" in loaders:
        tm = evaluate_loader(model, loaders["test"], dev, ab_scale=cfg.ab_scale,
                             data_ab_scale=cfg.ab_scale, max_batches=max_batches)
        with open(p("test_metrics.json"), "w") as f:
            json.dump(tm, f, indent=2)
        result["test_metrics"] = tm
    return result


# --------------------------------------------------------------------------- plotting
@torch.no_grad()
def save_comparison_grid(models: dict, dataset, indices, device, path: str,
                         data_ab_scale: float = AB_SCALE) -> str:
    """models: {"Team/V1": (model, ab_scale), "V2": (model, ab_scale)} -> PNG grid
    columns: Grayscale | <models...> | Ground Truth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = torch.device(device)
    cols = ["Grayscale", *models.keys(), "Ground Truth"]
    fig, axes = plt.subplots(len(indices), len(cols), figsize=(3 * len(cols), 3 * len(indices)), squeeze=False)
    for r, idx in enumerate(indices):
        L, ab = dataset[idx]
        gray = np.repeat(((L[0].numpy() + 1) / 2)[..., None], 3, -1)
        imgs = [gray]
        for m, s in models.values():
            m.eval()
            pred = m(L[None].to(dev)).float().cpu()[0]
            imgs.append(lab_to_rgb(L, pred, s))
        imgs.append(lab_to_rgb(L, ab, data_ab_scale))
        for c, im in enumerate(imgs):
            axes[r, c].imshow(np.clip(im, 0, 1))
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(cols[c])
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_loss_curves(histories: dict, path: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in histories.items():
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], label=f"{name} train")
        axes[0].plot(ep, [r["val_loss"] for r in h], "--", label=f"{name} val")
        axes[1].plot(ep, [r["val_l1_ab"] for r in h], label=name)
    axes[0].set_title("Loss (own criterion)")
    axes[1].set_title("Val L1(ab) - comparable")
    for a in axes:
        a.set_xlabel("epoch")
        a.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
