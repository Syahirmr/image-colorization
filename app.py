"""Streamlit studio: Automatic Image Colorization — Julay U-Net vs V1 Clean U-Net vs V2 ResNet34-UNet (COCO 2017).

Run locally:  .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""
from __future__ import annotations

import html
import io
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from src.inference import colorize_array, load_checkpoint_model
from src.metrics import compute_image_metrics, hasler_susstrunk_colorfulness

ROOT = Path(__file__).resolve().parent
ARTIFACTS = Path(os.environ.get("TA_ARTIFACTS_DIR", ROOT / "artifacts"))
SAMPLES = ROOT / "samples"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")
MAX_INPUT_SIDE = 1600
AB_SCALE = 128.0
DEVICE = "cpu"

TITLE = "Automatic Image Colorization"
SUBTITLE = ("Evaluasi Komparatif Julay U-Net, V1 Clean U-Net, dan V2 Pretrained ResNet34-UNet "
            "pada COCO 2017")
PILLS = ["COCO 2017 · 10k/2k/2k", "CIELAB L → ab", "Aspect-Ratio Safe"]

MODEL_SPECS = {
    "v2": {"label": "V2 — ResNet34-UNet (Pretrained + Hybrid Loss)", "short": "V2 ResNet34-UNet", "tag": "V2",
           "file": "v2_best_fp16.pt", "model_name": "v2_resnet34_unet", "ab_scale": AB_SCALE,
           "backbone": "ResNet34 ImageNet (torchvision) + decoder U-Net bilinear",
           "loss": "High-Chroma L1 (w = 1 + 0.5·chroma) + 0.1·VGG16 Perceptual",
           "lr": "2e-4", "batch": "64", "epochs": "25", "scheduler": "AdamW + CosineAnnealingLR, EMA 0.999",
           "finding": "Terbaik di semua metrik; transfer learning memberi prior semantik objek."},
    "v1": {"label": "V1 — Clean U-Net (Scratch)", "short": "V1 Clean U-Net", "tag": "V1",
           "file": "v1_best_fp16.pt", "model_name": "v1_unet", "ab_scale": AB_SCALE,
           "backbone": "U-Net 4-level dari nol (base 64, ~13M parameter)",
           "loss": "Smooth L1 (β = 0.1)",
           "lr": "2e-4", "batch": "64", "epochs": "25", "scheduler": "AdamW + CosineAnnealingLR, EMA 0.999",
           "finding": "Arsitektur identik Julay U-Net; selisih performa murni dari perbaikan pipeline."},
    "team": {"label": "Julay U-Net (Baseline Awal)", "short": "Julay U-Net", "tag": "Julay U-Net",
             "file": "julay_best.pt", "model_name": "v1_unet", "ab_scale": AB_SCALE,
             "backbone": "U-Net 4-level dari nol (base 64, ~13M parameter)",
             "loss": "Smooth L1 + bobot low-chroma terbalik (1 − chroma)",
             "lr": "3e-4", "batch": "32", "epochs": "50", "scheduler": "AdamW + Warmup (500 step) + Cosine, EMA 0.999",
             "finding": "Desaturasi kuat; pipeline memakai vertical flip & ab-jitter."},
}
COMPARE_ORDER = ["team", "v1", "v2"]
TEAM_DISPLAY = "Julay U-Net"
# CSV row names -> UI labels (CSV itself untouched)
TABLE_DISPLAY_NAMES = {"Team (julay)": TEAM_DISPLAY, "V1 UNet": "V1 Clean U-Net"}

LIVE_RULES = {"PSNR (dB)": "max", "SSIM": "max", "MAE RGB": "min", "MAE ab": "min",
              "Colorfulness": "closest", "Latensi (s)": "min"}
LIVE_FMT = {"PSNR (dB)": "{:.2f}", "SSIM": "{:.4f}", "MAE RGB": "{:.4f}", "MAE ab": "{:.2f}",
            "Colorfulness": "{:.2f}", "Latensi (s)": "{:.2f}"}
BENCH_RULES = {"PSNR": "max", "SSIM": "max", "MAE_RGB": "min", "MAE_ab": "min", "Colorfulness": "closest"}
BENCH_FMT = {"PSNR": "{:.2f}", "SSIM": "{:.4f}", "MAE_RGB": "{:.4f}", "MAE_ab": "{:.2f}",
             "Colorfulness": "{:.2f}", "Colorfulness_GT": "{:.2f}"}
HIGHLIGHT_CSS = "background-color:#EFF6FF;color:#1E40AF;font-weight:700"


# ============================================================== helpers (UI-free, unit-tested)
def discover_artifacts(art_dir: Path | str = ARTIFACTS) -> dict:
    """Return {name: Path|None} for every expected artifact."""
    art_dir = Path(art_dir)
    names = {k: s["file"] for k, s in MODEL_SPECS.items()}
    names.update({"table": "comparison_table.csv", "loss": "loss_curves.png", "grid": "comparison_grid.png"})
    return {k: (art_dir / f if (art_dir / f).is_file() else None) for k, f in names.items()}


def list_samples(sample_dir: Path | str = SAMPLES) -> list:
    """Real sample images in samples/ (sorted)."""
    d = Path(sample_dir)
    return sorted(p for p in d.glob("*") if p.suffix.lower() in IMG_EXTS) if d.is_dir() else []


def load_image(src) -> np.ndarray:
    """bytes / path / file-like / PIL -> RGB uint8 HxWx3 (EXIF-rotation corrected, alpha dropped)."""
    if isinstance(src, np.ndarray):
        img = Image.fromarray(src)
    elif isinstance(src, Image.Image):
        img = src
    elif isinstance(src, (bytes, bytearray)):
        img = Image.open(io.BytesIO(src))
    else:
        img = Image.open(src)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))


def cap_image(rgb: np.ndarray, max_side: int = MAX_INPUT_SIDE):
    """Downscale so longest side <= max_side, preserving aspect ratio. Returns (img, (h0,w0), (h,w))."""
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return rgb, (h, w), rgb.shape[:2]


def to_gray_l(rgb: np.ndarray) -> np.ndarray:
    """Visualise the L channel (what the model sees) as 3-channel uint8."""
    L = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[..., 0]
    g = np.clip(L / 100.0 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.stack([g] * 3, -1)


def run_colorize(model, rgb: np.ndarray, max_side: int = 256, ab_scale: float = AB_SCALE):
    t0 = time.perf_counter()
    with torch.no_grad():
        out = colorize_array(model, rgb, DEVICE, max_side=max_side, ab_scale=ab_scale)
    return out, time.perf_counter() - t0


def live_metrics(pred_uint8: np.ndarray, gt_uint8: np.ndarray) -> dict:
    """Metrics vs ground truth; MAE ab in CIELAB units."""
    p = pred_uint8.astype(np.float32) / 255.0
    t = gt_uint8.astype(np.float32) / 255.0
    pab = cv2.cvtColor(p, cv2.COLOR_RGB2LAB)[..., 1:]
    tab = cv2.cvtColor(t, cv2.COLOR_RGB2LAB)[..., 1:]
    return compute_image_metrics(p, t, pab, tab)


def colorfulness_u8(rgb_uint8: np.ndarray) -> float:
    return hasler_susstrunk_colorfulness(rgb_uint8.astype(np.float32) / 255.0)


def png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def synthetic_sample(h: int = 360, w: int = 540) -> np.ndarray:
    """Tiny built-in colourful scene (sky, sun, grass, red house) used as fallback sample."""
    y = np.linspace(0, 1, h)[:, None, None]
    img = np.broadcast_to((1 - y) * np.array([90, 160, 235]) + y * np.array([200, 225, 250]), (h, w, 3)).copy()
    img[int(h * 0.62):] = np.array([70, 150, 60])
    cv2.circle(img, (int(w * 0.8), int(h * 0.2)), int(h * 0.09), (250, 200, 40), -1)
    cv2.rectangle(img, (int(w * 0.2), int(h * 0.42)), (int(w * 0.42), int(h * 0.72)), (190, 40, 40), -1)
    tri = np.array([[int(w * 0.18), int(h * 0.42)], [int(w * 0.31), int(h * 0.28)], [int(w * 0.44), int(h * 0.42)]])
    cv2.fillPoly(img, [tri], (110, 60, 40))
    return np.clip(img, 0, 255).astype(np.uint8)


def load_comparison_table(path) -> pd.DataFrame | None:
    if path is None or not Path(path).is_file():
        return None
    return pd.read_csv(path, index_col=0)


def display_table(df: pd.DataFrame) -> pd.DataFrame:
    """Rename CSV row labels for display only (e.g. 'Team (julay)' -> 'Julay U-Net')."""
    return df.rename(index=TABLE_DISPLAY_NAMES)


def find_row(df: pd.DataFrame, which: str):
    """Locate a model row by role ('team' | 'v1' | 'v2') regardless of raw/display naming."""
    for i in df.index:
        s = str(i).lower()
        if which == "team" and ("team" in s or "julay" in s):
            return i
        if which in ("v1", "v2") and s.startswith(which):
            return i
    return None


def kpi_deltas(df: pd.DataFrame) -> dict | None:
    """V2 vs Julay U-Net deltas from the 2,000-image test table."""
    team, v2 = find_row(df, "team"), find_row(df, "v2")
    if team is None or v2 is None:
        return None
    t, v = df.loc[team], df.loc[v2]
    return {"psnr_db": float(v["PSNR"] - t["PSNR"]),
            "mae_ab_pct": float((v["MAE_ab"] - t["MAE_ab"]) / t["MAE_ab"] * 100),
            "ssim": float(v["SSIM"] - t["SSIM"]),
            "colorfulness_x": float(v["Colorfulness"] / max(t["Colorfulness"], 1e-9))}


def best_rows(df: pd.DataFrame, rules: dict, target: float | None = None,
              exclude=("Ground Truth",)) -> dict:
    """{column: best row label}. rules: 'max' | 'min' | 'closest' (to `target`). Excluded rows ignored."""
    cand = df.drop(index=[i for i in exclude if i in df.index])
    out = {}
    for col, rule in rules.items():
        if col not in cand.columns:
            continue
        s = pd.to_numeric(cand[col], errors="coerce").dropna()
        if s.empty:
            continue
        if rule == "max":
            out[col] = s.idxmax()
        elif rule == "min":
            out[col] = s.idxmin()
        elif rule == "closest" and target is not None and np.isfinite(target):
            out[col] = (s - target).abs().idxmin()
    return out


def styled_table(df: pd.DataFrame, rules: dict, fmt: dict, target: float | None = None,
                 exclude=("Ground Truth",), index_name: str = "Model"):
    """Pandas Styler: formatted decimals, na_rep '—', soft-tint highlight of best (non-GT) row per column."""
    best = best_rows(df, rules, target, exclude)
    flat = df.copy()
    flat.index.name = index_name
    flat = flat.reset_index()
    labels = flat[index_name]

    def _hl(col):
        b = best.get(col.name, object())
        return [HIGHLIGHT_CSS if labels.loc[i] == b else "" for i in col.index]

    fmt = {k: v for k, v in fmt.items() if k in flat.columns}
    return (flat.style.format(na_rep="—").format(fmt, na_rep="—")
            .apply(_hl, axis=0).hide(axis="index"))


def load_model_uncached(key: str, art_dir: Path | str = ARTIFACTS):
    """Load one model in FP32 on CPU (FP16 ckpts are up-cast). Returns None if file missing."""
    spec = MODEL_SPECS[key]
    path = Path(art_dir) / spec["file"]
    if not path.is_file():
        return None
    model = load_checkpoint_model(spec["model_name"], str(path), DEVICE)
    return model.float().eval()


@st.cache_resource(show_spinner=False, max_entries=3)
def get_model(key: str):
    """Lazy, per-key cached model (team / v1 / v2 loaded only when first needed)."""
    return load_model_uncached(key)


# ============================================================== design system
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root { --ink:#111827; --muted:#6B7280; --line:#E5E7EB; --paper:#FFFFFF; --accent:#1D4ED8; --tint:#EFF6FF; }
html, body, .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, h1, h2, h3, h4, h5, h6,
label, button, input, textarea, [data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"],
.stTabs [data-baseweb="tab"] { font-family: 'Plus Jakarta Sans', system-ui, sans-serif !important; }
[data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded' !important; }
code, .mono { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }
.block-container { padding-top: 1.5rem !important; padding-bottom: 3rem !important; max-width: 1400px; }
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDecoration"] { display: none !important; visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { color: var(--ink); letter-spacing: -0.015em; }

/* masthead */
.masthead { border-bottom: 1px solid var(--line); padding-bottom: 1rem; margin-bottom: 0.25rem; }
.masthead .eyebrow { font: 600 0.72rem 'JetBrains Mono', monospace; color: var(--accent); letter-spacing: 0.08em; text-transform: uppercase; }
.masthead h1 { font-size: 2.05rem; font-weight: 800; margin: 0.2rem 0 0.25rem 0; padding: 0; line-height: 1.15; }
.masthead p.sub { color: #374151; font-size: 1rem; margin: 0 0 0.7rem 0; max-width: 60rem; }
.pill { display: inline-block; font: 500 0.74rem 'JetBrains Mono', monospace; color: #1F2937; background: var(--paper);
        border: 1px solid var(--line); border-radius: 999px; padding: 0.18rem 0.65rem; margin: 0 0.4rem 0.3rem 0; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.75rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 0.95rem; color: var(--muted); padding: 0.7rem 0; background: transparent; }
.stTabs [aria-selected="true"] { color: var(--ink) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); height: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* sections / cards */
.section-label { font: 600 0.72rem 'JetBrains Mono', monospace; color: var(--muted); letter-spacing: 0.08em;
                 text-transform: uppercase; margin: 1.2rem 0 0.5rem 0; }
.card { background: var(--paper); border: 1px solid var(--line); border-radius: 8px; padding: 1rem 1.1rem; height: 100%; }
.card h4 { margin: 0 0 0.15rem 0; font-size: 1rem; font-weight: 700; }
.card .tag { font: 500 0.7rem 'JetBrains Mono', monospace; color: var(--accent); }
.card dl { margin: 0.6rem 0 0 0; display: grid; grid-template-columns: 6.2rem 1fr; row-gap: 0.35rem; column-gap: 0.6rem; font-size: 0.85rem; }
.card dt { color: var(--muted); font-weight: 500; }
.card dd { margin: 0; color: var(--ink); }
.card dd.mono { font-size: 0.8rem; }
.card .finding { margin-top: 0.75rem; padding-top: 0.6rem; border-top: 1px dashed var(--line); font-size: 0.85rem; color: #374151; }
.note { font-size: 0.88rem; color: #374151; line-height: 1.55; }
.note b { color: var(--ink); }

/* image captions (separate from the Streamlit image toolbar, never clipped) */
.img-cap { font: 600 0.78rem 'Plus Jakarta Sans', sans-serif; color: var(--ink); margin: 0.35rem 0 0.1rem 0;
           white-space: normal; overflow-wrap: anywhere; line-height: 1.3; }
.img-cap span { display: block; font: 400 0.7rem 'JetBrains Mono', monospace; color: var(--muted); margin-top: 0.1rem; }

/* dimension strip */
.dimstrip { display: flex; flex-wrap: wrap; gap: 0; border: 1px solid var(--line); border-radius: 8px; background: var(--paper);
            margin: 0.75rem 0 0.9rem 0; }
.dimstrip div { padding: 0.45rem 0.9rem; border-right: 1px solid var(--line); font: 500 0.78rem 'JetBrains Mono', monospace; color: var(--ink); }
.dimstrip div:last-child { border-right: none; }
.dimstrip small { display: block; font: 500 0.66rem 'Plus Jakarta Sans', sans-serif; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }

/* KPI bar & delta cards */
.kpibar { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); border: 1px solid var(--line); border-radius: 8px;
          background: var(--paper); margin: 0.9rem 0; }
.kpibar > div { padding: 0.7rem 0.9rem; border-right: 1px solid var(--line); }
.kpibar > div:last-child { border-right: none; }
.kpibar .k { font: 600 0.68rem 'Plus Jakarta Sans', sans-serif; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
.kpibar .v { font: 600 1.25rem 'JetBrains Mono', monospace; color: var(--ink); margin-top: 0.15rem; }
.kpibar .s { font: 400 0.7rem 'JetBrains Mono', monospace; color: var(--muted); }
.kpigrid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.75rem; margin: 0.5rem 0 1rem 0; }
.kpicard { background: var(--paper); border: 1px solid var(--line); border-radius: 8px; padding: 0.85rem 1rem; }
.kpicard .k { font: 600 0.7rem 'Plus Jakarta Sans', sans-serif; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
.kpicard .v { font: 600 1.6rem 'JetBrains Mono', monospace; color: var(--ink); margin: 0.2rem 0 0.1rem 0; }
.kpicard .d { font: 500 0.78rem 'JetBrains Mono', monospace; }
.kpicard .d.good { color: #047857; } .kpicard .d.bad { color: #B91C1C; }
.kpicard .c { font-size: 0.72rem; color: var(--muted); margin-top: 0.2rem; }

/* styled tables */
.ed-table { overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; background: var(--paper); margin: 0.4rem 0 0.6rem 0; }
.ed-table table { width: 100%; border-collapse: collapse; font: 400 0.84rem 'JetBrains Mono', monospace; }
.ed-table th { font: 600 0.72rem 'Plus Jakarta Sans', sans-serif; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em;
               text-align: right; padding: 0.6rem 0.9rem; border-bottom: 1px solid var(--line); background: #FAFAF9; }
.ed-table td { text-align: right; padding: 0.55rem 0.9rem; border-bottom: 1px solid #F1F1EF; color: var(--ink); }
.ed-table tr:last-child td { border-bottom: none; }
.ed-table th:first-child, .ed-table td:first-child { text-align: left; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 600; }
.table-note { font-size: 0.76rem; color: var(--muted); }

/* pipeline diagram */
.pipeline { display: grid; grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr; align-items: stretch; gap: 0.5rem; margin: 0.5rem 0 1rem 0; }
.stage { background: var(--paper); border: 1px solid var(--line); border-radius: 8px; padding: 0.8rem 0.9rem; }
.stage .n { font: 600 0.68rem 'JetBrains Mono', monospace; color: var(--accent); }
.stage .t { font-weight: 700; font-size: 0.92rem; margin: 0.15rem 0; color: var(--ink); }
.stage .d { font-size: 0.78rem; color: var(--muted); line-height: 1.4; }
.arrow { align-self: center; color: #9CA3AF; font: 500 1.1rem 'JetBrains Mono', monospace; }
.split { display: grid; grid-template-columns: 10fr 2fr 2fr; border-radius: 8px; overflow: hidden; border: 1px solid var(--line); margin: 0.4rem 0 0.5rem 0; }
.split div { padding: 0.55rem 0.8rem; font: 600 0.78rem 'JetBrains Mono', monospace; color: #FFFFFF; }
.split .tr { background: #1D4ED8; } .split .va { background: #60A5FA; } .split .te { background: #111827; }

/* sidebar */
section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] .sb-title { font-weight: 800; font-size: 1.05rem; color: var(--ink); margin-bottom: 0.2rem; }
section[data-testid="stSidebar"] .sb-sub { font: 500 0.7rem 'JetBrains Mono', monospace; color: var(--muted); margin-bottom: 0.6rem; }
.spec-list { font-size: 0.8rem; line-height: 1.5; margin: 0 0 0.6rem 0; }
.spec-list b { display: block; color: var(--ink); margin-top: 0.3rem; }
.spec-list span { font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; color: #374151; }
@media (max-width: 900px) { .kpibar, .kpigrid { grid-template-columns: repeat(2, 1fr); } .pipeline { grid-template-columns: 1fr; } .arrow { display: none; } }
</style>
"""


def _html(markup: str, where=st):
    where.markdown(markup, unsafe_allow_html=True)


def _esc(s) -> str:
    return html.escape(str(s))


def _section(label: str, where=st):
    _html(f'<div class="section-label">{_esc(label)}</div>', where)


def _framed_image(col, img, label: str, sub: str = ""):
    with col.container(border=True):
        st.image(img, width="stretch")
        _html(f'<div class="img-cap">{_esc(label)}' + (f"<span>{_esc(sub)}</span>" if sub else "") + "</div>")


def _render_table(styler, note: str = ""):
    _html(f'<div class="ed-table">{styler.to_html()}</div>')
    if note:
        _html(f'<div class="table-note">{note}</div>')


def masthead():
    pills = "".join(f'<span class="pill">{_esc(p)}</span>' for p in PILLS)
    _html(f'<div class="masthead"><div class="eyebrow">Computer Vision Research Studio · Tugas Akhir Deep Learning</div>'
          f'<h1>{_esc(TITLE)}</h1><p class="sub">{_esc(SUBTITLE)}</p>{pills}</div>')


# ============================================================== sidebar
def sidebar(arts: dict) -> dict:
    sb = st.sidebar
    _html('<div class="sb-title">Konfigurasi Studio</div><div class="sb-sub">CPU · FP32 · lazy model cache</div>', sb)
    mode = sb.radio("Mode", ["Single Model", "Bandingkan 3 Model"])
    model_key = "v2"
    if mode == "Single Model":
        labels = {MODEL_SPECS[k]["label"]: k for k in ["v2", "v1", "team"]}
        model_key = labels[sb.selectbox("Model", list(labels), index=0)]
    input_mode = sb.radio("Input", ["Foto Berwarna (Evaluasi vs GT)", "Foto Hitam-Putih (Restorasi)"])
    max_side = sb.segmented_control("Resolusi inferensi", [256, 384, 512], default=256,
                                    format_func=lambda v: f"{v} px") or 256
    sb.caption("Sisi terpanjang saat inferensi. 256 px = sesuai training & tercepat; 384/512 px = detail lebih "
               "halus, lebih lambat di CPU.")
    missing = [MODEL_SPECS[k]["short"] for k in MODEL_SPECS if arts[k] is None]
    if missing:
        sb.warning(f"Checkpoint tidak ditemukan: {', '.join(missing)}. Model terkait dinonaktifkan.")
    with sb.expander("Spesifikasi Model", expanded=False):
        items = []
        for k in ["v2", "v1", "team"]:
            s = MODEL_SPECS[k]
            items.append(f"<b>{_esc(s['short'])}</b>"
                         f"<span>Backbone: {_esc(s['backbone'])}</span><br>"
                         f"<span>Loss: {_esc(s['loss'])}</span><br>"
                         f"<span>LR {s['lr']} · Batch {s['batch']} · Epochs {s['epochs']}</span>")
        _html('<div class="spec-list">' + "".join(items) + "</div>")
        st.caption("Dataset: COCO train2017 subset 10k/2k/2k · seed=42 · 256×256 · CIELAB (ab/128).")
    return {"mode": mode, "model_key": model_key, "gt_mode": input_mode.startswith("Foto Berwarna"),
            "max_side": int(max_side)}


# ============================================================== tab 1: studio
def _get_input():
    with st.container(border=True):
        c1, c2 = st.columns([3, 2], gap="medium")
        up = c1.file_uploader("Unggah citra", type=["jpg", "jpeg", "png", "webp"],
                              help="JPG, PNG, WEBP · maks 20 MB")
        c1.caption("JPG, PNG, WEBP · maks 20 MB")
        real = list_samples()
        options = [f"samples/{p.name}" for p in real] or ["Sampel sintetis (fallback)"]
        pick = c2.selectbox("Sampel cepat", options, index=None, placeholder="Pilih sampel…",
                            help="Tambahkan foto ke folder samples/ agar muncul di daftar ini.")
        c2.caption(f"{len(real)} sampel nyata tersedia di samples/" if real else
                   "Folder samples/ kosong; tersedia sampel sintetis.")
    if up is not None:
        return load_image(up.getvalue()), up.name
    if pick is None:
        return None, None
    if pick.startswith("samples/"):
        return load_image(SAMPLES / pick.split("/", 1)[1]), pick
    return synthetic_sample(), "synthetic.png"


def _dimstrip(h0, w0, h, w, max_side):
    capped = " (dibatasi)" if (h, w) != (h0, w0) else ""
    _html('<div class="dimstrip">'
          f'<div><small>Dimensi asli</small>{w0}×{h0} px</div>'
          f'<div><small>Diproses</small>{w}×{h} px{capped}</div>'
          f'<div><small>Resolusi inferensi</small>{max_side} px sisi terpanjang</div>'
          f'<div><small>Rasio aspek</small>{w0 / h0:.3f} dipertahankan</div></div>')


def _kpi_bar(m: dict | None, seconds: float, out_rgb: np.ndarray):
    def cell(k, v, s=""):
        return f'<div><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
    if m is not None:
        cells = [cell("PSNR ↑", f"{m['psnr']:.2f}", "dB"), cell("SSIM ↑", f"{m['ssim']:.4f}"),
                 cell("MAE RGB ↓", f"{m['mae_rgb']:.4f}"), cell("MAE ab ↓", f"{m['mae_ab']:.2f}", "CIELAB"),
                 cell("Colorfulness", f"{m['colorfulness_pred']:.2f}", f"GT {m['colorfulness_gt']:.2f}")]
    else:
        na = "tanpa ground truth"
        cells = [cell("PSNR ↑", "—", na), cell("SSIM ↑", "—", na), cell("MAE RGB ↓", "—", na),
                 cell("MAE ab ↓", "—", na), cell("Colorfulness", f"{colorfulness_u8(out_rgb):.2f}", "hasil")]
    cells.append(cell("Latensi", f"{seconds:.2f}", "detik · CPU"))
    _html('<div class="kpibar">' + "".join(cells) + "</div>")


def tab_demo(cfg: dict, arts: dict):
    rgb, name = _get_input()
    if rgb is None:
        _html('<div class="note" style="margin-top:0.8rem">Unggah citra atau pilih sampel untuk memulai. '
              'Mode <b>Foto Berwarna</b> menghitung metrik terhadap citra asli sebagai ground truth; '
              'mode <b>Foto Hitam-Putih</b> mewarnai citra grayscale tanpa referensi.</div>')
        return
    rgb, (h0, w0), (h, w) = cap_image(rgb, MAX_INPUT_SIDE)
    _dimstrip(h0, w0, h, w, cfg["max_side"])
    gray = to_gray_l(rgb)
    gt = rgb if cfg["gt_mode"] else None
    if not cfg["gt_mode"]:
        rgb = gray  # restoration mode: model only ever sees L anyway
    stem = Path(name).stem

    if cfg["mode"] == "Single Model":
        key = cfg["model_key"]
        spec = MODEL_SPECS[key]
        if arts[key] is None:
            st.warning(f"Checkpoint {spec['file']} tidak ada di artifacts/. Model {spec['short']} dinonaktifkan.")
            return
        with st.spinner(f"Memuat dan menjalankan {spec['short']}…"):
            out, sec = run_colorize(get_model(key), rgb, cfg["max_side"], spec["ab_scale"])
        cols = st.columns(3 if gt is not None else 2, gap="small")
        _framed_image(cols[0], gray, "Input Grayscale (L)", "kanal luminans CIELAB")
        _framed_image(cols[1], out, f"Hasil Pewarnaan · {spec['short']}", f"{w}×{h} px")
        if gt is not None:
            _framed_image(cols[2], gt, "Ground Truth", "citra asli")
        _kpi_bar(live_metrics(out, gt) if gt is not None else None, sec, out)
        st.download_button("Unduh hasil (PNG)", png_bytes(out), file_name=f"{stem}_{key}_colorized.png",
                           mime="image/png")
        return

    # compare all
    avail = [k for k in COMPARE_ORDER if arts[k] is not None]
    for k in COMPARE_ORDER:
        if arts[k] is None:
            st.warning(f"{MODEL_SPECS[k]['short']}: checkpoint {MODEL_SPECS[k]['file']} tidak ditemukan, dilewati.")
    if not avail:
        return
    results, rows = {}, []
    with st.spinner("Menjalankan model yang tersedia…"):
        for k in avail:
            out, sec = run_colorize(get_model(k), rgb, cfg["max_side"], MODEL_SPECS[k]["ab_scale"])
            results[k] = out
            row = {"Model": MODEL_SPECS[k]["short"], "PSNR (dB)": np.nan, "SSIM": np.nan, "MAE RGB": np.nan,
                   "MAE ab": np.nan}
            if gt is not None:
                m = live_metrics(out, gt)
                row.update({"PSNR (dB)": m["psnr"], "SSIM": m["ssim"], "MAE RGB": m["mae_rgb"],
                            "MAE ab": m["mae_ab"], "Colorfulness": m["colorfulness_pred"]})
            else:
                row["Colorfulness"] = colorfulness_u8(out)
            row["Latensi (s)"] = sec
            rows.append(row)
    panels = [("Grayscale", gray, "input L")] + [(MODEL_SPECS[k]["short"], results[k], f"{rows[i]['Latensi (s)']:.2f} s")
                                                 for i, k in enumerate(avail)]
    if gt is not None:
        panels.append(("Ground Truth", gt, "citra asli"))
    for col, (cap, im, sub) in zip(st.columns(len(panels), gap="small"), panels):
        _framed_image(col, im, cap, sub)

    df = pd.DataFrame(rows).set_index("Model")
    gt_cf = None
    if gt is not None:
        gt_cf = colorfulness_u8(gt)
        df.loc["Ground Truth", "Colorfulness"] = gt_cf
    else:
        df = df.drop(columns=["PSNR (dB)", "SSIM", "MAE RGB", "MAE ab"])
    _section("Metrik live citra ini")
    note = ("Sorotan biru = terbaik per kolom (maks PSNR/SSIM; min MAE & latensi; Colorfulness paling dekat GT). "
            "Baris Ground Truth tidak ikut dinilai.")
    _render_table(styled_table(df, LIVE_RULES, LIVE_FMT, target=gt_cf), note)

    _section("Unduh hasil")
    tags = {MODEL_SPECS[k]["tag"]: k for k in ["v2", "v1", "team"] if k in results}
    d1, d2 = st.columns([3, 2], gap="medium")
    choice = d1.segmented_control("Pilih output model", list(tags), default=list(tags)[0],
                                  label_visibility="collapsed") or list(tags)[0]
    k = tags[choice]
    d2.download_button(f"Unduh {MODEL_SPECS[k]['short']} (PNG)", png_bytes(results[k]),
                       file_name=f"{stem}_{k}_colorized.png", mime="image/png", width="stretch")


# ============================================================== tab 2: results
def _kpi_card(k: str, v: str, d: str, good: bool, c: str) -> str:
    return (f'<div class="kpicard"><div class="k">{k}</div><div class="v">{v}</div>'
            f'<div class="d {"good" if good else "bad"}">{d}</div><div class="c">{c}</div></div>')


def tab_results(arts: dict):
    df = load_comparison_table(arts["table"])
    if df is None:
        st.warning("artifacts/comparison_table.csv tidak ditemukan. Tabel dan kartu KPI dinonaktifkan.")
    else:
        d = kpi_deltas(df)
        team, v1, v2 = find_row(df, "team"), find_row(df, "v1"), find_row(df, "v2")
        _section(f"V2 ResNet34-UNet vs {TEAM_DISPLAY} · 2.000 citra held-out test")
        if d:
            v = df.loc[v2]
            vs = f"vs {TEAM_DISPLAY}"
            _html('<div class="kpigrid">'
                  + _kpi_card("PSNR ↑", f"{v['PSNR']:.2f}", f"{d['psnr_db']:+.2f} dB", d["psnr_db"] > 0, vs)
                  + _kpi_card("SSIM ↑", f"{v['SSIM']:.4f}", f"{d['ssim']:+.4f}", d["ssim"] > 0, vs)
                  + _kpi_card("MAE ab ↓", f"{v['MAE_ab']:.2f}", f"{d['mae_ab_pct']:+.1f}%", d["mae_ab_pct"] < 0, vs)
                  + _kpi_card("Colorfulness", f"{v['Colorfulness']:.2f}", f"≈{d['colorfulness_x']:.2f}× lebih berwarna",
                              d["colorfulness_x"] > 1, f"{vs} · GT {v.get('Colorfulness_GT', float('nan')):.2f}")
                  + "</div>")
        _section("Benchmark lengkap")
        shown = display_table(df)
        target = float(df["Colorfulness_GT"].mean()) if "Colorfulness_GT" in df.columns else None
        _render_table(styled_table(shown, BENCH_RULES, BENCH_FMT, target=target),
                      "Sorotan biru = terbaik per kolom; Colorfulness dinilai paling dekat ke Colorfulness_GT. "
                      "MAE ab dalam satuan CIELAB. Rata-rata atas 2.000 citra test (seed=42).")
        if team is not None and v1 is not None and v2 is not None:
            t, a, b = df.loc[team], df.loc[v1], df.loc[v2]
            _html('<div class="note" style="margin-top:0.6rem">'
                  f'<b>Dekomposisi ablasi.</b> {TEAM_DISPLAY} → V1 (arsitektur identik, hanya pipeline diperbaiki): '
                  f'PSNR <span class="mono">{a["PSNR"] - t["PSNR"]:+.2f} dB</span>, Colorfulness '
                  f'<span class="mono">{t["Colorfulness"]:.2f} → {a["Colorfulness"]:.2f}</span>. '
                  f'V1 → V2 (encoder pretrained + hybrid loss): PSNR <span class="mono">{b["PSNR"] - a["PSNR"]:+.2f} dB</span>, '
                  f'MAE ab <span class="mono">{a["MAE_ab"]:.2f} → {b["MAE_ab"]:.2f}</span>.</div>')

    _section("Visualisasi")
    s1, s2 = st.tabs(["Galeri Perbandingan", "Kurva Training"])
    with s1:
        if arts["grid"] is None:
            st.warning("artifacts/comparison_grid.png tidak ditemukan.")
        else:
            g1, g2 = st.columns([5, 2], gap="medium")
            with g1.container(border=True):
                st.image(str(arts["grid"]), width="stretch")
                _html('<div class="img-cap">Grayscale | Julay U-Net | V1 | V2 | Ground Truth'
                      '<span>8 sampel dari 2.000 citra held-out test</span></div>')
            _html('<div class="note"><b>Perbaikan pipeline.</b> Vertical flip dan ab-jitter menghasilkan '
                  'statistik warna yang tidak realistis (langit di bawah, rona acak), sedangkan bobot '
                  '(1 − chroma) justru mendorong prediksi ke abu-abu. Menghapus ketiganya menjelaskan lonjakan '
                  'Colorfulness dari Julay U-Net ke V1.<br><br>'
                  '<b>Transfer learning.</b> Encoder ResNet34 ImageNet membawa prior semantik (langit, vegetasi, '
                  'kulit), sehingga V2 memilih warna yang lebih konsisten per objek.<br><br>'
                  '<b>Ambiguitas one-to-many.</b> Objek seperti pakaian, mobil, atau bangunan sah memiliki banyak '
                  'warna; loss regresi menekan prediksi ke rata-rata sehingga hasil cenderung kecokelatan dan '
                  'kurang saturasi dibanding GT.<br><br>'
                  '<b>Analisis error, baris 7.</b> Terlihat color bleeding: warna merembes melewati batas objek '
                  'karena kanal ab diprediksi pada 256 px lalu di-upsample bilinear, sehingga tepi tipis '
                  'kehilangan presisi spasial.</div>', g2)
    with s2:
        if arts["loss"] is None:
            st.warning("artifacts/loss_curves.png tidak ditemukan.")
        else:
            l1, l2 = st.columns([5, 2], gap="medium")
            with l1.container(border=True):
                st.image(str(arts["loss"]), width="stretch")
                _html('<div class="img-cap">Kurva loss dan Val L1(ab)<span>V1 vs V2 · 25 epoch</span></div>')
            _html('<div class="note"><b>Cara membaca.</b> Loss training kedua model memakai kriteria berbeda '
                  '(Smooth L1 vs hybrid), sehingga pembanding yang setara adalah <b>Val L1(ab)</b>.<br><br>'
                  'V2 turun lebih cepat sejak epoch awal berkat bobot pretrained, dan konvergen ke Val L1(ab) '
                  'lebih rendah. Checkpoint terbaik dipilih dari Val L1(ab) terendah, bukan epoch terakhir.</div>', l2)


# ============================================================== tab 3: methodology
def tab_method():
    _section("Pipeline inferensi")
    stages = [
        ("01", "Input Citra", "RGB atau grayscale, ukuran bebas; dibatasi 1600 px untuk menjaga RAM."),
        ("02", "Konversi CIELAB (Kanal L)", "L dinormalisasi ke [−1, 1]; hanya luminans yang dilihat model."),
        ("03", "Prediksi Kanal ab (CNN)", "U-Net / ResNet34-UNet, output tanh 2 kanal × 128."),
        ("04", "Rekonstruksi Aspect-Ratio Safe", "Reflect-pad ke kelipatan 32, upsample ab ke resolusi asli, gabung L asli."),
    ]
    parts = []
    for i, (n, t, d) in enumerate(stages):
        parts.append(f'<div class="stage"><div class="n">{n}</div><div class="t">{_esc(t)}</div>'
                     f'<div class="d">{_esc(d)}</div></div>')
        if i < len(stages) - 1:
            parts.append('<div class="arrow">→</div>')
    _html('<div class="pipeline">' + "".join(parts) + "</div>")

    _section("Perbandingan model")
    cols = st.columns(3, gap="small")
    for col, k in zip(cols, COMPARE_ORDER):
        s = MODEL_SPECS[k]
        _html(f'<div class="card"><div class="tag">{_esc(s["tag"])}</div><h4>{_esc(s["short"])}</h4><dl>'
              f'<dt>Backbone</dt><dd>{_esc(s["backbone"])}</dd>'
              f'<dt>Loss</dt><dd>{_esc(s["loss"])}</dd>'
              f'<dt>Hyperparam</dt><dd class="mono">lr {s["lr"]} · batch {s["batch"]} · {s["epochs"]} epoch</dd>'
              f'<dt>Scheduler</dt><dd>{_esc(s["scheduler"])}</dd></dl>'
              f'<div class="finding">{_esc(s["finding"])}</div></div>', col)

    _section("Integritas split data")
    c1, c2 = st.columns([3, 2], gap="medium")
    _html('<div class="split"><div class="tr">10.000 Train</div><div class="va">2.000 Val</div>'
          '<div class="te">2.000 Test</div></div>'
          '<div class="table-note mono">COCO train2017 · sorted → random.Random(42).shuffle → slice · split_manifest.json</div>', c1)
    _html('<div class="note"><b>Anti-leakage.</b> Ketiga subset disjoint dan identik untuk semua model; '
          'test set 2.000 citra hanya dipakai sekali di akhir. Checkpoint dipilih dari validation set.<br>'
          '<b>Perbaikan dari baseline Julay U-Net:</b> tanpa vertical flip, tanpa ab-jitter, bobot chroma '
          'positif (1 + 0.5·chroma), training AMP + AdamW + CosineAnnealingLR di Colab Pro L4.</div>', c2)


# ============================================================== entry
def main():
    st.set_page_config(page_title="Automatic Image Colorization", layout="wide")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    _html(CSS)
    masthead()
    arts = discover_artifacts()
    cfg = sidebar(arts)
    t1, t2, t3 = st.tabs(["Studio Inferensi", "Hasil Eksperimen (2.000 Test)", "Arsitektur & Metodologi"])
    with t1:
        tab_demo(cfg, arts)
    with t2:
        tab_results(arts)
    with t3:
        tab_method()


if __name__ == "__main__":
    main()
