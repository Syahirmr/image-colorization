"""Evaluation metrics: PSNR, SSIM, MAE_RGB, MAE_ab, Hasler-Susstrunk colorfulness."""
from __future__ import annotations

import numpy as np
import torch
from skimage.metrics import structural_similarity

from .color import AB_SCALE, lab_to_rgb


def hasler_susstrunk_colorfulness(rgb_float: np.ndarray) -> float:
    """Colorfulness index (Hasler & Susstrunk 2003) on 0-255 scale; input HxWx3 float in [0,1]."""
    x = np.asarray(rgb_float, dtype=np.float64) * 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(std + 0.3 * mean)


def compute_image_metrics(pred_rgb, target_rgb, pred_ab, target_ab) -> dict:
    """pred/target_rgb: HxWx3 float [0,1]; pred/target_ab: ab arrays in CIELAB units (any shape)."""
    pred_rgb = np.clip(np.asarray(pred_rgb, dtype=np.float64), 0, 1)
    target_rgb = np.clip(np.asarray(target_rgb, dtype=np.float64), 0, 1)
    mse = float(np.mean((pred_rgb - target_rgb) ** 2))
    psnr = 100.0 if mse <= 1e-12 else float(10.0 * np.log10(1.0 / mse))
    ssim = float(structural_similarity(pred_rgb, target_rgb, channel_axis=-1, data_range=1.0))
    return {
        "psnr": psnr,
        "ssim": ssim,
        "mae_rgb": float(np.mean(np.abs(pred_rgb - target_rgb))),
        "mae_ab": float(np.mean(np.abs(np.asarray(pred_ab, np.float64) - np.asarray(target_ab, np.float64)))),
        "colorfulness_pred": hasler_susstrunk_colorfulness(pred_rgb),
        "colorfulness_gt": hasler_susstrunk_colorfulness(target_rgb),
    }


@torch.no_grad()
def evaluate_loader(model, loader, device, ab_scale: float = AB_SCALE, data_ab_scale: float = AB_SCALE,
                    max_batches: int | None = None) -> dict:
    """Mean/std metrics over the whole loader.

    ab_scale: scale the *model* was trained with (110.0 for legacy team ckpts).
    data_ab_scale: scale used by the dataset to normalise targets (128.0 by default).
    MAE_ab is reported in CIELAB units so models with different scales stay comparable.
    """
    model.eval()
    dev = torch.device(device)
    rows = []
    for bi, (L, ab) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        L = L.to(dev)
        with torch.autocast(device_type=dev.type, enabled=(dev.type == "cuda")):
            pred = model(L)
        pred = pred.float().cpu()
        L = L.cpu()
        for i in range(L.shape[0]):
            p_rgb = lab_to_rgb(L[i], pred[i], ab_scale)
            t_rgb = lab_to_rgb(L[i], ab[i], data_ab_scale)
            rows.append(compute_image_metrics(p_rgb, t_rgb, pred[i].numpy() * ab_scale,
                                              ab[i].numpy() * data_ab_scale))
    out = {"n_images": len(rows)}
    if rows:
        for k in rows[0]:
            v = np.array([r[k] for r in rows])
            out[f"{k}_mean"] = float(v.mean())
            out[f"{k}_std"] = float(v.std())
    return out
