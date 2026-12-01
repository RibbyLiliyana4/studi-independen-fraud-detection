# Fraud Detection Transaksi Keuangan

Pipeline deteksi fraud transaksi keuangan berbasis XGBoost dan rekayasa fitur matematika keuangan (dataset PaySim & validasi eksternal ULB Credit Card Fraud), lengkap dengan masking PII (UU PDP No. 27/2022), atribusi TreeSHAP, serta evaluasi sensitif biaya (*Expected Loss* & *Net Loss Saved*).

## Struktur Folder
```
fraud-detection-vinix7/
├── Dataset/
│   ├── paysim/PS_20174392719_1491204439457_log.csv
│   └── Credit Card Fraud ULB/creditcard.csv
├── src/
│   ├── privacy_utils.py            # Hashing SHA-256 (salted) & masking PII
│   ├── plot_utils.py               # Render grafik PNG 300 DPI via Pillow
│   ├── 01_eda_and_privacy.py       # EDA, uji Benford's Law, sampel masking
│   ├── 02_feature_engineering.py   # Temporal split 80:20 & fitur turunan
│   ├── 03_train_experiments.py     # Training & evaluasi Exp A, B1, B2, C, D + ULB
│   └── 04_cost_and_shap.py         # Analisis biaya, TreeSHAP & export grafik
├── api/
│   └── main.py                     # FastAPI REST API (/health, /predict)
├── dashboard/
│   └── app.py                      # Streamlit dashboard
├── models/                         # Model terlatih, config.json, sample_stream.csv
├── outputs/
│   ├── results_summary.json
│   └── figures/
├── ssl_stub.py                     # Stub lokal jika _ssl/_multiprocessing diblokir Windows policy
├── run_api.py                      # Launcher FastAPI lokal
├── run_dashboard.py                # Launcher Streamlit lokal
└── requirements.txt
```

## Menjalankan Pipeline Training (Opsional)
Model sudah tersedia di `models/`. Jika ingin menjalankan ulang dari awal:
```powershell
uv run --python .venv python src/01_eda_and_privacy.py
uv run --python .venv python src/02_feature_engineering.py
uv run --python .venv python src/03_train_experiments.py
uv run --python .venv python src/04_cost_and_shap.py
```

## Menjalankan Aplikasi Lokal

Buka dua terminal terpisah di root proyek:

1. **FastAPI REST API** (`http://127.0.0.1:8000`, Swagger UI di `/docs`):
   ```powershell
   uv run --python .venv python run_api.py
   ```

2. **Streamlit Dashboard** (`http://localhost:8501`):
   ```powershell
   uv run --python .venv python run_dashboard.py
   ```
   *(Jika dijalankan tanpa FastAPI aktif, dashboard otomatis memakai fallback inferensi lokal).*
