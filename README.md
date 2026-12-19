# Automatic Image Colorization Using U-Net (Kelompok MizOne)

Workspace for the Deep Learning Final Project (**Tugas Akhir / TA**): automatic grayscale-to-RGB image colorization using a PyTorch **U-Net** in **CIELAB** color space (predicting chrominance channels `a, b` from luminance channel `L`) on **MS COCO 2017**.

## Project Team (Kelompok MizOne)

Recorded in [`docs/MizOne.docx`](docs/MizOne.docx):
- Muhammad Agung Julyansyah
- Syahir MR
- Firman Adi Nugraha
- Muhammad Zaki A
- Azka Assetya D

## Current Workspace Status (Stage 0 Complete)

- **Stage 0 (Workspace Audit & Structure Cleanup)** is complete.
- **Primary executed notebook:** [`colorization_unet_coco.ipynb`](colorization_unet_coco.ipynb) — executed in Google Colab (GPU) on `val2017` (4,750 train / 250 val images, 20 epochs), with stdout training logs and an embedded 4×3 sample grid figure preserved inside the notebook.
- **Mirror script:** [`colorization_unet.py`](colorization_unet.py) — percent-formatted (`# %%`) Python script containing the same executable code as the notebook.
- **Missing locally:** COCO 2017 dataset (`data/`), trained model checkpoints (`checkpoints/best.pt`, `checkpoints/last.pt`), standalone output files (`samples.png`, `hasil.png`), dependency specification (`requirements.txt`), Streamlit demo app, and Git repository initialization (`.git`).

## Directory Overview

```text
TA/
├── README.md
├── colorization_unet_coco.ipynb   # Primary executed Colab notebook (untouched)
├── colorization_unet.py           # # %% script mirror of notebook (untouched)
└── docs/
    ├── MizOne.docx
    ├── U-Net blueprint pitchdeck.docx
    ├── Pitch_Deck_Automatic_Image_Colorization_U-Net.pptx
    ├── workspace_inventory.md
    ├── workspace_structure.md
    └── context_windows.md
```

## Documentation Index

- [`docs/workspace_inventory.md`](docs/workspace_inventory.md) — Complete categorized inventory, SHA-256 verification, notebook inspection summary, and observed gaps.
- [`docs/workspace_structure.md`](docs/workspace_structure.md) — Current vs. proposed target folder structure, classification of artifacts, and cleanup rationale.
- [`docs/context_windows.md`](docs/context_windows.md) — Compact handoff brief and constraints for future engineering stages and AI agents.
- [`docs/MizOne.docx`](docs/MizOne.docx) — Team roster, literature review table (6 papers, 2023–2026), and title/dataset declaration.
- [`docs/U-Net blueprint pitchdeck.docx`](docs/U-Net blueprint pitchdeck.docx) — Project proposal and 5-slide pitch deck blueprint.
- [`docs/Pitch_Deck_Automatic_Image_Colorization_U-Net.pptx`](docs/Pitch_Deck_Automatic_Image_Colorization_U-Net.pptx) — Draft 5-slide pitch deck presentation.

## Local Environment Note

- Observed system interpreter: `C:\Python314\python.exe` (`Python 3.14.0`).
- Installed packages checked: `cv2`, `numpy`, `matplotlib`, `PIL`, `streamlit`, `jupyter`, `nbformat`.
- **Not installed in this interpreter:** `torch`, `torchvision` (no `requirements.txt` or `.venv` exists in the workspace yet).
- **Do not run training or modify notebook outputs** until Stage 1 (Notebook & Training Analysis) is explicitly initiated.
