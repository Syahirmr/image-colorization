"""Fast offline smoke tests for app.py helpers (no Streamlit server launched)."""
import os
import py_compile
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app  # noqa: E402  (main() only runs under `streamlit run`)


def test_app_compiles():
    py_compile.compile(os.path.join(ROOT, "app.py"), doraise=True)


def test_load_and_cap_preserves_aspect_ratio():
    from PIL import Image
    import io
    rgb = np.random.default_rng(0).integers(0, 256, (1800, 3200, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    img = app.load_image(buf.getvalue())
    assert img.shape == (1800, 3200, 3) and img.dtype == np.uint8
    capped, orig, new = app.cap_image(img, 1600)
    assert orig == (1800, 3200) and max(new) == 1600 and capped.shape[:2] == new
    assert abs(new[1] / new[0] - 3200 / 1800) < 0.01
    small, _, same = app.cap_image(np.zeros((100, 50, 3), np.uint8), 1600)
    assert same == (100, 50)
    # RGBA + grayscale inputs become RGB
    assert app.load_image(Image.new("RGBA", (20, 10))).shape == (10, 20, 3)
    assert app.load_image(Image.new("L", (20, 10))).shape == (10, 20, 3)


def test_live_metrics_on_dummy_image():
    gt = app.synthetic_sample(120, 180)
    noisy = np.clip(gt.astype(int) + np.random.default_rng(1).integers(-10, 10, gt.shape), 0, 255).astype(np.uint8)
    m = app.live_metrics(noisy, gt)
    assert 20 < m["psnr"] < 60 and 0 < m["ssim"] <= 1 and 0 <= m["mae_rgb"] < 0.1 and m["mae_ab"] >= 0
    assert m["colorfulness_gt"] > 0
    gray = app.to_gray_l(gt)
    assert gray.shape == gt.shape and app.colorfulness_u8(gray) < 1e-6
    assert app.png_bytes(gt)[:8] == b"\x89PNG\r\n\x1a\n"


def test_artifact_discovery_and_table(tmp_path):
    empty = app.discover_artifacts(tmp_path)
    assert set(empty) >= {"team", "v1", "v2", "table", "loss", "grid"} and all(v is None for v in empty.values())
    assert app.load_model_uncached("v2", tmp_path) is None  # graceful when missing
    (tmp_path / "comparison_table.csv").write_text(
        ",PSNR,SSIM,MAE_RGB,MAE_ab,Colorfulness,Colorfulness_GT\n"
        "Team (julay),23.49,0.922,0.0509,9.122,11.386,41.2\n"
        "V2 ResNet34-UNet,24.477,0.9274,0.0436,7.858,22.23,41.2\n")
    arts = app.discover_artifacts(tmp_path)
    assert arts["table"] is not None and arts["v2"] is None
    df = app.load_comparison_table(arts["table"])
    d = app.kpi_deltas(df)
    shown = app.display_table(df)
    assert "Julay U-Net" in shown.index and "Team (julay)" not in shown.index
    assert "Team (julay)" in df.index  # raw CSV row name untouched
    assert app.kpi_deltas(shown) is not None  # KPI lookup works on display names too
    assert app.MODEL_SPECS["team"]["short"] == "Julay U-Net" and "Team" not in app.MODEL_SPECS["team"]["label"]
    assert abs(d["psnr_db"] - 0.987) < 1e-3 and -14.5 < d["mae_ab_pct"] < -13.5 and d["colorfulness_x"] > 1.9


@pytest.mark.skipif(not os.path.isfile(os.path.join(ROOT, "artifacts", "v2_best_fp16.pt")),
                    reason="artifacts/v2_best_fp16.pt not present")
def test_v2_lazy_load_and_inference():
    import torch
    model = app.load_model_uncached("v2")
    assert model is not None and not model.training
    assert all(p.dtype == torch.float32 for p in model.parameters())
    out, sec = app.run_colorize(model, app.synthetic_sample(180, 320), max_side=256)
    assert out.shape == (180, 320, 3) and out.dtype == np.uint8 and sec > 0


def test_best_rows_and_styled_table():
    import pandas as pd
    df = pd.DataFrame({
        "PSNR (dB)": [23.0, 24.5, np.nan], "SSIM": [0.90, 0.93, np.nan], "MAE RGB": [0.05, 0.04, np.nan],
        "MAE ab": [9.0, 7.5, np.nan], "Colorfulness": [12.0, 30.0, 35.0], "Latensi (s)": [0.2, 0.5, np.nan],
    }, index=pd.Index(["Julay U-Net", "V2 ResNet34-UNet", "Ground Truth"], name="Model"))
    best = app.best_rows(df, app.LIVE_RULES, target=35.0)
    assert best["PSNR (dB)"] == "V2 ResNet34-UNet" and best["MAE ab"] == "V2 ResNet34-UNet"
    assert best["Latensi (s)"] == "Julay U-Net" and best["Colorfulness"] == "V2 ResNet34-UNet"
    assert "Ground Truth" not in best.values()
    html = app.styled_table(df, app.LIVE_RULES, app.LIVE_FMT, target=35.0).to_html()
    assert "—" in html and "#EFF6FF" in html and "24.50" in html and ">nan<" not in html
    # benchmark table from CSV with display names
    csv = os.path.join(ROOT, "artifacts", "comparison_table.csv")
    if os.path.isfile(csv):
        raw = app.load_comparison_table(csv)
        shown = app.display_table(raw)
        assert app.find_row(shown, "team") == "Julay U-Net" and app.find_row(raw, "team") == "Team (julay)"
        bh = app.styled_table(shown, app.BENCH_RULES, app.BENCH_FMT, target=float(raw["Colorfulness_GT"].mean())).to_html()
        assert "Julay U-Net" in bh and "Team (julay)" not in bh


def test_ui_strings_clean():
    import re
    src = open(os.path.join(ROOT, "app.py"), encoding="utf-8").read()
    emoji = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u2B00-\u2BFF]")
    assert not emoji.findall(src), emoji.findall(src)
    for bad in ("5 Kotak", "(jujur)", '"Team'):
        assert bad not in src.replace('"Team (julay)": TEAM_DISPLAY', ""), bad
    assert app.list_samples(os.path.join(ROOT, "nonexistent_dir")) == []
