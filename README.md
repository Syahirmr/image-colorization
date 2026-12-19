# Automatic Image Colorization (COCO 2017)

Studi ablasi dan aplikasi demo pewarnaan citra grayscale otomatis pada ruang warna **CIELAB** (prediksi kanal krominansi `ab` dari kanal luminansi `L`). Proyek ini membandingkan tiga tahapan pengembangan model pada split data yang identik: **Julay U-Net** (baseline awal), **V1 Clean U-Net** (perbaikan pipeline pelatihan), dan **V2 ResNet34-UNet** (pretrained encoder + hybrid loss).

Repositori ini juga menyertakan aplikasi web interaktif berbasis **Streamlit** (`app.py`) dengan dukungan inferensi *aspect-ratio-safe* pada CPU menggunakan bobot ringan FP16.

---

## Hasil Evaluasi (2.000 Held-Out Test Set)

Seluruh model dievaluasi secara *apple-to-apple* pada **2.000 citra uji independen** dari subset 14.000 citra COCO 2017 `train2017` (`seed=42`, rasio `10.000 train / 2.000 val / 2.000 test`, `AB_SCALE = 128.0`).

| Model | PSNR (dB) | SSIM | MAE RGB | MAE ab (Lab) | Colorfulness (Pred) | Colorfulness (GT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Julay U-Net** (Baseline Awal) | 23.49 | 0.9220 | 0.0509 | 9.12 | 11.39 | 41.23 |
| **V1 Clean U-Net** (Scratch) | 23.85 | 0.9231 | 0.0473 | 8.47 | 19.92 | 41.23 |
| **V2 ResNet34-UNet** (Pretrained + Hybrid) | **24.48** | **0.9274** | **0.0436** | **7.86** | **22.23** | 41.23 |

*Catatan arah metrik: PSNR dan SSIM makin tinggi makin baik; MAE RGB dan MAE ab makin kecil makin akurat; Colorfulness (Hasler-Susstrunk) idealnya mendekati nilai Ground Truth (`41.23 +/- 21.61`).*

### Temuan Utama
1. **Dampak perbaikan pipeline (Julay U-Net -> V1 Clean U-Net):** Arsitektur keduanya 100% identik (U-Net 4-level dari nol). Menghapus *vertical flip*, *ab-jitter*, serta bobot *low-chroma* terbalik (`1 - chroma`) menaikkan *Colorfulness* sebesar **+74.9%** (`11.39 -> 19.92`) dan PSNR **+0.36 dB**.
2. **Dampak transfer learning & hybrid loss (V1 -> V2 ResNet34-UNet):** Menggunakan encoder ResNet34 *pretrained* ImageNet dan kombinasi *High-Chroma Weighted L1 + VGG16 Perceptual Loss* meningkatkan performa di seluruh metrik, dengan total kenaikan **+0.99 dB PSNR**, penurunan error warna **MAE ab -13.9%**, dan *Colorfulness* hampir **2x lipat** dibanding baseline awal.
3. **Keterbatasan & analisis error:**
   - **Ambiguitas *one-to-many*:** Warna objek buatan manusia (cat kendaraan, pakaian, papan tanda) dan kondisi pencahayaan ekstrem (*golden hour*) tidak dapat ditentukan secara pasti hanya dari kanal kecerahan `L`.
   - **Overshoot lokal pada V2:** Pada area pantulan kaca/dedaunan yang kompleks (baris ke-7 grid uji), bobot *high-chroma* sesekali menimbulkan *color bleeding* hijau-biru yang terlalu pekat.

---

## Visualisasi Hasil & Kurva Pelatihan

### Perbandingan Kualitatif (Test Set)
Urutan kolom: `Grayscale | Julay U-Net | V1 Clean U-Net | V2 ResNet34-UNet | Ground Truth`.

![Perbandingan Visual Model](artifacts/comparison_grid.png)

### Kurva Loss Pelatihan (V1 vs V2)

![Kurva Loss Pelatihan](artifacts/loss_curves.png)

---

## Konfigurasi Model

| Aspek | Julay U-Net | V1 Clean U-Net | V2 ResNet34-UNet |
| :--- | :--- | :--- | :--- |
| **Backbone** | U-Net 4-level scratch (~13M param) | U-Net 4-level scratch (~13M param) | ResNet34 ImageNet + U-Net bilinear decoder |
| **Loss Function** | Smooth L1 + bobot low-chroma (`1 - chroma`) | Smooth L1 (`beta = 0.1`) | High-Chroma L1 (`1 + 0.5*chroma`) + `0.1` VGG16 Perceptual |
| **Optimizer & LR** | AdamW, `lr = 3e-4`, `batch = 32` | AdamW, `lr = 2e-4`, `batch = 64` | AdamW, `lr = 2e-4`, `batch = 64` |
| **Epoch & Schedule** | 50 epoch, Warmup 500 step + Cosine, EMA 0.999 | 25 epoch, CosineAnnealingLR, EMA 0.999 | 25 epoch, CosineAnnealingLR, EMA 0.999 |
| **Bobot Deploy (FP16)** | `artifacts/julay_best.pt` (25.6 MB) | `artifacts/v1_best_fp16.pt` (25.6 MB) | `artifacts/v2_best_fp16.pt` (46.9 MB) |

---

## Struktur Repositori

```text
.
├── app.py                          # Aplikasi demo interaktif Streamlit
├── .streamlit/config.toml          # Tema dan konfigurasi upload Streamlit
├── requirements.txt                # Dependensi inferensi (PyTorch CPU-ready)
├── src/
│   ├── config.py                   # Konfigurasi eksperimen & auto batch size
│   ├── color.py                    # Konversi RGB <-> CIELAB (OpenCV & differentiable PyTorch)
│   ├── dataset.py                  # Ekstraksi selektif COCO 2017 & split deterministik (seed=42)
│   ├── models.py                   # BaselineUNet (V1/Julay) & ResNet34UNet (V2)
│   ├── losses.py                   # BaselineSmoothL1Loss & HybridColorLoss (FP32-safe AMP)
│   ├── metrics.py                  # PSNR, SSIM, MAE RGB, MAE ab, dan Colorfulness
│   ├── inference.py                # Inferensi aspect-ratio-safe (reflect pad kelipatan 32)
│   └── train.py                    # Loop pelatihan AMP, checkpoint resume, & ekspor FP16
├── notebooks/
│   └── train_colab_pro.ipynb       # Notebook pelatihan & evaluasi GPU (Google Colab)
├── artifacts/                      # Bobot model FP16, tabel metrik, kurva, & grid visual
├── samples/                        # 5 citra uji siap pakai untuk demo cepat
└── tests/
    ├── test_pipeline.py            # Unit test modul inti (offline CPU)
    └── test_app_smoke.py           # Smoke test aplikasi Streamlit & formatting tabel
```

---

## Menjalankan Aplikasi Secara Lokal

### 1. Clone dan siapkan environment Python (3.11 - 3.13)
```bash
git clone https://github.com/Syahirmr/image-colorization.git
cd image-colorization
python -m venv .venv
```

Aktifkan virtual environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Linux / macOS:** `source .venv/bin/activate`

### 2. Install dependensi dan jalankan Streamlit
```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi berjalan di `http://localhost:8501`. Bobot model di folder `artifacts/` dimuat secara *lazy* (`@st.cache_resource`) agar hemat memori pada perangkat CPU.

### 3. Menjalankan unit test
```bash
pytest -q tests/test_pipeline.py tests/test_app_smoke.py
```

---

## Reproduksi Pelatihan

Pelatihan V1 dan V2 dijalankan pada GPU **NVIDIA L4 (Google Colab Pro)** menggunakan [`notebooks/train_colab_pro.ipynb`](notebooks/train_colab_pro.ipynb). Notebook mengunduh arsip `train2017.zip` ke penyimpanan lokal VM, melakukan ekstraksi selektif untuk 14.000 citra berdasarkan `seed=42` agar identik dengan baseline tim, lalu menyimpan metrik, grafik, dan bobot FP16 ke Google Drive.

---

## Pengembang

- **Syahir Mohamad Ramdhan** — Teknik Informatika, UIN Sunan Gunung Djati Bandung ([GitHub](https://github.com/Syahirmr))
- Kredit baseline awal: arsitektur dan checkpoint pembanding `Julay U-Net` bersumber dari repositori rekan tim (`joelaey/u-net-colorization-coco-2017`).