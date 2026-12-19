"""CIELAB <-> sRGB conversion utilities.

Normalisation convention (standardised):
    L_norm  = lab_L / 50 - 1          in [-1, 1]
    ab_norm = lab_ab / ab_scale       ~[-1, 1]  (ab_scale = 128.0; legacy team ckpts used 110.0)
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

AB_SCALE = 128.0

# OpenCV D65 white point and XYZ->linear sRGB matrix
_XN, _YN, _ZN = 0.950456, 1.0, 1.088754
_XYZ2RGB = torch.tensor([
    [3.240479, -1.53715, -0.498535],
    [-0.969256, 1.875991, 0.041556],
    [0.055648, -0.204043, 1.057311],
], dtype=torch.float32)


def rgb_to_lab_tensors(rgb: np.ndarray, ab_scale: float = AB_SCALE):
    """rgb uint8 HxWx3 -> (L 1xHxW, ab 2xHxW) float32 tensors, normalised."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L = torch.from_numpy(np.ascontiguousarray(lab[..., 0] / 50.0 - 1.0)).unsqueeze(0).float()
    ab = torch.from_numpy(np.ascontiguousarray(lab[..., 1:] / ab_scale)).permute(2, 0, 1).float()
    return L, ab


def lab_to_rgb(L: torch.Tensor, ab: torch.Tensor, ab_scale: float = AB_SCALE) -> np.ndarray:
    """L (1xHxW), ab (2xHxW) normalised -> RGB float32 HxWx3 in [0,1] (OpenCV)."""
    L = (L.detach().float().cpu().numpy()[0] + 1.0) * 50.0
    ab = ab.detach().float().cpu().numpy().transpose(1, 2, 0) * ab_scale
    lab = np.dstack([L, ab]).astype(np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)


def _f_inv(t: torch.Tensor) -> torch.Tensor:
    delta = 6.0 / 29.0
    return torch.where(t > delta, t.clamp(min=1e-6) ** 3, 3 * delta ** 2 * (t - 4.0 / 29.0))


def lab_to_rgb_torch(L: torch.Tensor, ab: torch.Tensor, ab_scale: float = AB_SCALE) -> torch.Tensor:
    """Differentiable Lab->sRGB. L: Bx1xHxW, ab: Bx2xHxW (normalised) -> Bx3xHxW in [0,1].

    Always computed in float32; fractional powers use clamp(min=1e-6) to avoid NaN grads.
    """
    L = L.float()
    ab = ab.float()
    l_ = (L + 1.0) * 50.0
    a = ab[:, 0:1] * ab_scale
    b = ab[:, 1:2] * ab_scale
    fy = (l_ + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    x = _f_inv(fx) * _XN
    y = _f_inv(fy) * _YN
    z = _f_inv(fz) * _ZN
    xyz = torch.cat([x, y, z], dim=1)
    m = _XYZ2RGB.to(device=xyz.device, dtype=xyz.dtype)
    rgb_lin = torch.einsum("ij,bjhw->bihw", m, xyz).clamp(0.0, 1.0)
    safe = rgb_lin.clamp(min=1e-6)
    rgb = torch.where(rgb_lin > 0.0031308, 1.055 * safe ** (1.0 / 2.4) - 0.055, 12.92 * rgb_lin)
    return rgb.clamp(0.0, 1.0)
