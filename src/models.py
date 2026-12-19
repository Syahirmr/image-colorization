"""V1 BaselineUNet (team-checkpoint compatible) and V2 ResNet34-UNet."""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, i: int, o: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, i: int, skip: int, o: int):
        super().__init__()
        self.conv = DoubleConv(i + skip, o)

    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([s, x], dim=1))


class BaselineUNet(nn.Module):
    """Exact layer-name parity with team `UNet` (loads best.pt / best_ema.pt strict=True)."""

    def __init__(self, base_ch: int = 64):
        super().__init__()
        c = base_ch
        self.e1 = DoubleConv(1, c)
        self.e2 = DoubleConv(c, c * 2)
        self.e3 = DoubleConv(c * 2, c * 4)
        self.e4 = DoubleConv(c * 4, c * 8)
        self.bottleneck = DoubleConv(c * 8, c * 8)
        self.pool = nn.MaxPool2d(2)
        self.u4 = Up(c * 8, c * 8, c * 4)
        self.u3 = Up(c * 4, c * 4, c * 2)
        self.u2 = Up(c * 2, c * 2, c)
        self.u1 = Up(c, c, c)
        self.out = nn.Conv2d(c, 2, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        s4 = self.e4(self.pool(s3))
        b = self.bottleneck(self.pool(s4))
        d = self.u4(b, s4)
        d = self.u3(d, s3)
        d = self.u2(d, s2)
        d = self.u1(d, s1)
        return torch.tanh(self.out(d))


class ResNet34UNet(nn.Module):
    """torchvision ResNet34 encoder + bilinear U-Net decoder, input L in [-1,1], output ab via tanh."""

    def __init__(self, pretrained: bool = True, dec_ch=(256, 128, 64, 64, 32)):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34
        r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1, self.bn1, self.relu, self.maxpool = r.conv1, r.bn1, r.relu, r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        del r
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        d4, d3, d2, d1, d0 = dec_ch
        self.up4 = Up(512, 256, d4)   # H/32 -> H/16
        self.up3 = Up(d4, 128, d3)    # -> H/8
        self.up2 = Up(d3, 64, d2)     # -> H/4
        self.up1 = Up(d2, 64, d1)     # -> H/2 (conv1 skip)
        self.up0 = Up(d1, 1, d0)      # -> H   (raw L skip)
        self.out = nn.Conv2d(d0, 2, 1)

    def forward(self, L):
        x = ((L + 1.0) * 0.5).repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        x0 = self.relu(self.bn1(self.conv1(x)))   # 64, H/2
        x1 = self.layer1(self.maxpool(x0))        # 64, H/4
        x2 = self.layer2(x1)                      # 128, H/8
        x3 = self.layer3(x2)                      # 256, H/16
        x4 = self.layer4(x3)                      # 512, H/32
        d = self.up4(x4, x3)
        d = self.up3(d, x2)
        d = self.up2(d, x1)
        d = self.up1(d, x0)
        d = self.up0(d, L)
        return torch.tanh(self.out(d))


ModelName = Literal["v1_unet", "v2_resnet34_unet"]


def build_model(model_name: ModelName, pretrained: bool = True, **kw) -> nn.Module:
    if model_name == "v1_unet":
        return BaselineUNet(base_ch=kw.get("base_ch", 64))
    if model_name == "v2_resnet34_unet":
        return ResNet34UNet(pretrained=pretrained)
    raise ValueError(f"Unknown model_name: {model_name}")
