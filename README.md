# 🐶 Dog Breed Classifier — Streamlit App (MobileNetV2 + LoRA, 2 File Terpisah)

Aplikasi web klasifikasi **120 ras anjing** berbasis **MobileNetV2 + LoRA (Low-Rank Adaptation)** yang memuat bobot secara modular dari **2 file terpisah**:
- `models/base-mobilenetv2.keras` (~9,2 MB) — *Base model* MobileNetV2 (frozen)
- `models/lora-head-adapter.npz` (~762 KB) — Bobot trainable `LoRAAdapter` + `output_layer`

## Struktur Folder
```text
streamlit_app/
├── app.py
├── requirements.txt
├── unique_breeds.json
├── README.md
└── models/
    ├── base-mobilenetv2.keras
    └── lora-head-adapter.npz
```

## Cara Deploy Gratis ke Streamlit Community Cloud
1. Buat repository baru di **GitHub** (publik).
2. Upload seluruh isi folder `streamlit_app/` ke repository tersebut (total ukuran < 11 MB, tidak perlu Git LFS).
3. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
4. Klik **Create app** → pilih repository GitHub kamu → set **Main file path** ke `app.py` → klik **Deploy**.
5. Tunggu ~2–3 menit sampai build selesai dan link publik aplikasi siap digunakan!

## Cara Menjalankan Lokal (Opsional)
```bash
pip install -r requirements.txt
streamlit run app.py
```
