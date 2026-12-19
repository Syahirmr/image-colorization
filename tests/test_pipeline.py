"""Fast offline CPU tests for the Phase 1 pipeline (no downloads)."""
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.color import AB_SCALE, lab_to_rgb, lab_to_rgb_torch, rgb_to_lab_tensors  # noqa: E402
from src.inference import colorize_array, load_checkpoint_model  # noqa: E402
from src.losses import HybridColorLoss  # noqa: E402
from src.metrics import compute_image_metrics  # noqa: E402
from src.models import BaselineUNet, ResNet34UNet  # noqa: E402

torch.manual_seed(0)


# ---- simulated team UNet (copy of legacy architecture; legacy file is not imported) ----
class _DC(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class _Up(nn.Module):
    def __init__(self, i, s, o):
        super().__init__()
        self.conv = _DC(i + s, o)


class _TeamUNet(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = _DC(1, c), _DC(c, c * 2), _DC(c * 2, c * 4), _DC(c * 4, c * 8)
        self.bottleneck = _DC(c * 8, c * 8)
        self.pool = nn.MaxPool2d(2)
        self.u4, self.u3 = _Up(c * 8, c * 8, c * 4), _Up(c * 4, c * 4, c * 2)
        self.u2, self.u1 = _Up(c * 2, c * 2, c), _Up(c, c, c)
        self.out = nn.Conv2d(c, 2, 1)


def _rand_rgb(h=64, w=64, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (h // 8, w // 8, 3), dtype=np.uint8)
    import cv2
    return cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)


# (a)
@pytest.mark.parametrize("ab_scale", [AB_SCALE, 110.0])
def test_lab_to_rgb_torch_matches_opencv(ab_scale):
    rgb = _rand_rgb(64, 96)
    L, ab = rgb_to_lab_tensors(rgb, ab_scale)
    ref = lab_to_rgb(L, ab, ab_scale)
    out = lab_to_rgb_torch(L[None], ab[None], ab_scale)[0].permute(1, 2, 0).numpy()
    assert np.abs(out - ref).mean() < 5e-3
    # round trip close to the original image
    assert np.abs(ref - rgb / 255.0).mean() < 5e-3


# (b)
@pytest.mark.parametrize("model", [BaselineUNet(base_ch=16), ResNet34UNet(pretrained=False)],
                         ids=["v1", "v2"])
def test_model_output_shape_and_range(model):
    model.eval()
    with torch.no_grad():
        y = model(torch.rand(2, 1, 256, 256) * 2 - 1)
    assert y.shape == (2, 2, 256, 256)
    assert y.min() >= -1 and y.max() <= 1


# (c)
def test_baseline_loads_team_state_dict_strict(tmp_path):
    team_sd = _TeamUNet(64).state_dict()
    m = BaselineUNet(64)
    m.load_state_dict(team_sd, strict=True)
    assert set(m.state_dict()) == set(team_sd)
    # raw + fp16-wrapped checkpoint via loader
    raw = tmp_path / "best.pt"
    torch.save(team_sd, raw)
    load_checkpoint_model("v1_unet", str(raw), "cpu")
    wrapped = tmp_path / "best_fp16.pt"
    torch.save({"ema": {k: (v.half() if v.is_floating_point() else v) for k, v in team_sd.items()}}, wrapped)
    load_checkpoint_model("v1_unet", str(wrapped), "cpu")


# (d)
def test_hybrid_loss_grads_and_chroma_weighting():
    crit = HybridColorLoss(lambda_perc=0.1, chroma_boost=0.5, pretrained_vgg=False)
    L = torch.rand(2, 1, 64, 64) * 2 - 1
    target = (torch.rand(2, 2, 64, 64) * 2 - 1) * 0.5
    pred = torch.zeros(2, 2, 64, 64, requires_grad=True)
    loss = crit(torch.tanh(pred + 0.1), target, L)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
    # same absolute error, high-chroma target must be penalised more than low-chroma target
    err = torch.full((1, 2, 8, 8), 0.1)
    hi = torch.full((1, 2, 8, 8), 0.6)
    lo = torch.zeros(1, 2, 8, 8)
    assert crit.weighted_l1(hi + err, hi) > crit.weighted_l1(lo + err, lo)


# (e)
def test_compute_image_metrics_bounds():
    rng = np.random.default_rng(1)
    t = rng.random((64, 64, 3)).astype(np.float32)
    p = np.clip(t + rng.normal(0, 0.05, t.shape), 0, 1).astype(np.float32)
    m = compute_image_metrics(p, t, rng.normal(0, 10, (2, 64, 64)), rng.normal(0, 10, (2, 64, 64)))
    assert 10 < m["psnr"] < 60
    assert -1 <= m["ssim"] <= 1
    assert 0 <= m["mae_rgb"] <= 1 and m["mae_ab"] >= 0
    assert m["colorfulness_pred"] >= 0 and m["colorfulness_gt"] >= 0
    same = compute_image_metrics(t, t, np.zeros(3), np.zeros(3))
    assert same["psnr"] == 100.0 and same["ssim"] > 0.999 and same["mae_rgb"] == 0
    gray = np.repeat(t[..., :1], 3, -1)
    assert compute_image_metrics(gray, t, 0, 0)["colorfulness_pred"] < 1e-6


# (f)
def test_colorize_array_preserves_non_square_shape():
    model = BaselineUNet(base_ch=8)
    out = colorize_array(model, _rand_rgb(180, 320), "cpu", max_side=128)
    assert out.shape == (180, 320, 3) and out.dtype == np.uint8


# (g)
def test_notebook_validates():
    import nbformat
    path = os.path.join(ROOT, "notebooks", "train_colab_pro.ipynb")
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    assert len([c for c in nb.cells if c.cell_type == "code"]) == 7
    assert all("id" in c for c in nb.cells)
