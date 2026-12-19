"""Aspect-ratio-safe inference and robust checkpoint loading."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .color import AB_SCALE
from .models import build_model


@torch.no_grad()
def colorize_array(model, rgb_uint8: np.ndarray, device, max_side: int = 256,
                   ab_scale: float = AB_SCALE) -> np.ndarray:
    """Colorize any HxW image (RGB or gray) -> uint8 HxWx3 at original resolution."""
    img = np.asarray(rgb_uint8)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[..., :3].astype(np.uint8)
    H, W = img.shape[:2]
    lab_full = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L_full = lab_full[..., 0]

    scale = min(1.0, max_side / max(H, W))
    h, w = max(1, round(H * scale)), max(1, round(W * scale))
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) if (h, w) != (H, W) else img
    L_small = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[..., 0] / 50.0 - 1.0

    dev = torch.device(device)
    x = torch.from_numpy(np.ascontiguousarray(L_small)).float()[None, None].to(dev)
    ph, pw = (-h) % 32, (-w) % 32
    if ph or pw:
        mode = "reflect" if (ph < h and pw < w) else "replicate"
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    model.eval()
    ab = model(x).float()[..., :h, :w]
    ab = F.interpolate(ab, size=(H, W), mode="bilinear", align_corners=False)
    ab = ab[0].permute(1, 2, 0).cpu().numpy() * ab_scale
    lab = np.dstack([L_full, ab]).astype(np.float32)
    rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def _extract_state_dict(obj, prefer: str = "ema"):
    if isinstance(obj, dict):
        order = [prefer, "model", "ema", "state_dict", "model_state_dict", "model_ema"]
        for k in order:
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
        return obj  # raw state_dict
    if hasattr(obj, "state_dict"):
        return obj.state_dict()
    raise TypeError(f"Unsupported checkpoint type: {type(obj)}")


def clean_state_dict(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k == "n_averaged":
            continue
        for p in ("module.", "_orig_mod."):
            while k.startswith(p):
                k = k[len(p):]
        if torch.is_tensor(v) and v.is_floating_point():
            v = v.float()
        out[k] = v
    return out


def load_checkpoint_model(model_name: str, ckpt_path: str, device, prefer: str = "ema",
                          strict: bool = True):
    """Load raw state_dict (team best.pt / best_ema.pt), wrapped dicts ("model"/"ema"), or FP16 weights."""
    try:
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = clean_state_dict(_extract_state_dict(obj, prefer))
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(sd, strict=strict)
    if isinstance(obj, dict) and "ab_scale" in obj:
        model.ab_scale = float(obj["ab_scale"])
    return model.to(device).eval()
