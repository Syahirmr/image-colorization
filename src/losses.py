"""Losses: clean V1 SmoothL1 baseline and V2 hybrid (chroma-weighted L1 + VGG perceptual)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .color import AB_SCALE, lab_to_rgb_torch


class BaselineSmoothL1Loss(nn.Module):
    def __init__(self, beta: float = 0.1):
        super().__init__()
        self.beta = beta

    def forward(self, pred_ab, target_ab, L=None):
        return F.smooth_l1_loss(pred_ab.float(), target_ab.float(), beta=self.beta)


class VGG16FeatureLoss(nn.Module):
    """L1 between frozen VGG16 relu2_2 and relu3_3 features (inputs RGB in [0,1])."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None).features[:16]
        self.slice1 = feats[:9]    # -> relu2_2
        self.slice2 = feats[9:16]  # -> relu3_3
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):  # always frozen / eval
        return super().train(False)

    def forward(self, pred_rgb, target_rgb):
        x = (pred_rgb - self.mean) / self.std
        y = (target_rgb - self.mean) / self.std
        x1, y1 = self.slice1(x), self.slice1(y)
        x2, y2 = self.slice2(x1), self.slice2(y1)
        return F.l1_loss(x1, y1) + F.l1_loss(x2, y2)


class HybridColorLoss(nn.Module):
    """Positive high-chroma weighted L1 (w = 1 + boost * chroma) + lambda * VGG perceptual (FP32)."""

    def __init__(self, lambda_perc: float = 0.1, chroma_boost: float = 0.5,
                 pretrained_vgg: bool = True, ab_scale: float = AB_SCALE):
        super().__init__()
        self.lambda_perc = lambda_perc
        self.chroma_boost = chroma_boost
        self.ab_scale = ab_scale
        self.vgg = VGG16FeatureLoss(pretrained=pretrained_vgg) if lambda_perc > 0 else None
        self.last = {}

    def weighted_l1(self, pred_ab, target_ab):
        t = target_ab.float()
        chroma = torch.sqrt(t[:, 0:1] ** 2 + t[:, 1:2] ** 2 + 1e-12).clamp(0.0, 1.0)
        w = 1.0 + self.chroma_boost * chroma  # upweights colourful pixels (NOT gray)
        return ((pred_ab.float() - t).abs() * w).mean()

    def forward(self, pred_ab, target_ab, L):
        l1 = self.weighted_l1(pred_ab, target_ab)
        total = l1
        perc = torch.zeros((), device=pred_ab.device)
        if self.vgg is not None:
            dev_type = pred_ab.device.type if pred_ab.device.type in ("cuda", "cpu") else "cpu"
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                pred_rgb = lab_to_rgb_torch(L.float(), pred_ab.float(), self.ab_scale)
                with torch.no_grad():
                    tgt_rgb = lab_to_rgb_torch(L.float(), target_ab.float(), self.ab_scale)
                perc = self.vgg(pred_rgb, tgt_rgb)
            total = total + self.lambda_perc * perc
        self.last = {"l1": float(l1.detach()), "perc": float(perc.detach())}
        return total
