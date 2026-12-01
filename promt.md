Kamu adalah Senior Machine Learning Engineer. Bangun proyek end-to-end "Sistem Deteksi Fraud Transaksi Keuangan Berbasis Pembelajaran Mesin Lanjut dan Rekayasa Fitur Matematika Keuangan" secara lokal, cepat, stabil, dan bebas data leakage.

=== BATASAN HARDWARE & PERFORMA (WAJIB DIPATUHI) ===
- Lingkungan: Laptop lokal, RAM 16 GB, CPU-only (Intel UHD Graphics, tanpa GPU NVIDIA).
- Dataset sudah tersedia di:
  1. `data/raw/PS_20174392719_1491204439457_log.csv` (PaySim, ~6,36 juta baris)
  2. `data/raw/creditcard.csv` (ULB Credit Card Fraud, 284.807 baris)
- Optimasi memori & kecepatan WAJIB:
  - Saat membaca PaySim, langsung filter `type.isin(['TRANSFER', 'CASH_OUT'])` (karena fraud hanya terjadi pada 2 tipe ini, menyusutkan data dari 6,36 juta ke ~2,77 juta baris) dan downcast numerik ke `float32`/`int32`.
  - Gunakan `XGBClassifier(tree_method="hist", n_jobs=-1, random_state=42)`.
  - Untuk SMOTE, gunakan `sampling_strategy=0.1` (bukan 1.0) dan HANYA terapkan di dalam fold/data training (tidak pernah pada validation/test) agar cepat (<10 detik) dan bebas data leakage.
  - Untuk Autoencoder (Eksperimen D), gunakan TensorFlow/Keras (`tensorflow-cpu`) jika versi Python mendukung (<=3.12); jika Python >=3.13 dan TensorFlow tidak tersedia, gunakan PyTorch CPU atau MLPRegressor dan catat di log. Latih Autoencoder pada 200.000 sampel acak transaksi normal (`isFraud == 0`) dari data training (`batch_size=1024`, `epochs=15`, `EarlyStopping`) lalu evaluasi pada SELURUH data testing.
  - Total waktu eksekusi seluruh pipeline training & evaluasi harus <= 10-15 menit di CPU.

=== STRUKTUR PROYEK YANG HARUS DIBANGUN ===
fraud-detection-vinix7/
├── data/raw/
├── src/
│   ├── 01_eda_and_privacy.py       # Statistik dataset, uji Benford's Law, lapisan etika UU PDP
│   ├── 02_feature_engineering.py   # Temporal split & rekayasa fitur matematika keuangan
│   ├── 03_train_experiments.py     # Eksperimen A, B (SMOTE vs scale_pos_weight), C, D + Uji ULB
│   ├── 04_cost_and_shap.py         # Expected Loss, optimasi threshold biaya, analisis sensitivitas, SHAP
│   └── privacy_utils.py            # Modul reusable untuk hashing SHA-256 (salted) & masking PII
├── api/
│   └── main.py                     # FastAPI REST API + Swagger UI + SHAP per transaksi + masking otomatis
├── dashboard/
│   └── app.py                      # Streamlit Dashboard terhubung ke FastAPI (simulasi aliran transaksi)
├── models/                         # Artifact model (.joblib/.pkl, scaler, threshold config, sample stream CSV)
├── outputs/
│   ├── results_summary.json        # WAJIB: Semua metrik numerik terstruktur untuk laporan akhir
│   └── figures/                    # WAJIB: Grafik PNG resolusi tinggi (300 DPI)
├── requirements.txt
└── README.md

=== SPESIFIKASI TEKNIS WAJIB (SESUAI PROPOSAL) ===

1. Lapisan Etika Data (Mengacu UU PDP No. 27 Tahun 2022) — `src/privacy_utils.py` & `01_eda_and_privacy.py`:
   - Buat generator identitas sintetis (nama nasabah Indonesia tiruan & nomor rekening 12 digit tiruan) yang dipetakan secara deterministik ke `nameOrig` dan `nameDest`.
   - Implementasikan pipeline pseudonimisasi (salted SHA-256 hash terpotong) dan penyensoran/masking sebagian karakter (contoh: `Budi Santoso` -> `B*** S******`, `123456789012` -> `********9012`).
   - Simpan bukti sebelum vs sesudah penyensoran (5 baris contoh) ke `outputs/results_summary.json` dan `outputs/figures/01_privacy_masking_table.png`.

2. Pra-pemrosesan & Temporal Split — `src/02_feature_engineering.py`:
   - Catat statistik mentah PaySim (total baris, distribusi `type`, jumlah & persentase fraud) SEBELUM filter, lalu filter hanya `TRANSFER` dan `CASH_OUT`.
   - Lakukan pembagian temporal berdasarkan kolom `step` (80% awal untuk train, 20% akhir untuk test; BUKAN random split) agar tidak terjadi kebocoran informasi masa depan.

3. Rekayasa Fitur Matematika Keuangan (Bebas Future Leakage):
   - `errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg`
   - `errorBalanceDest = oldbalanceDest + amount - newbalanceDest`
   - `drain_ratio_orig = amount / (oldbalanceOrg + 1e-6)` dan `is_orig_drained = (newbalanceOrig == 0).astype(int)`
   - `dest_velocity_count_24h` dan `dest_velocity_amount_24h`: kecepatan perputaran dana pada rekening tujuan (`nameDest`) menggunakan perhitungan kausal/historis per `nameDest` berdasarkan urutan `step` (jendela 24 jam ke belakang atau transaksi historis sebelumnya tanpa melihat masa depan; pastikan efisien dengan pandas vectorized/numpy agar tidak lambat).
   - Fitur Hukum Benford (`first_digit` = digit pertama non-nol dari `amount`, serta `benford_deviation` = selisih absolut antara proporsi empiris digit pertama pada data latih vs distribusi teoritis Benford `log10(1 + 1/d)`). Lakukan juga uji statistik Chi-Square / MAD untuk Benford's Law antara transaksi fraud vs non-fraud dan simpan hasilnya + grafik `outputs/figures/02_benford_law.png`.

4. Empat Skema Eksperimen Perbandingan + Uji Generalisasi ULB — `src/03_train_experiments.py`:
   Laporkan SEMUA eksperimen dengan metrik: **PR-AUC (Average Precision), Recall, Precision, F1-Score, False Positive Rate (FPR), TP, FP, TN, FN, dan Accuracy** (sebagai perbandingan mengapa Accuracy menipu).
   - **Eksperimen A (Baseline Rule-Based IF-THEN):** Replikasi aturan industri konvensional: tandai fraud jika `(amount >= threshold_nominal)` ATAU `(oldbalanceOrg > 0 dan newbalanceOrig == 0 dan type == 'TRANSFER')` (tentukan `threshold_nominal` misal persentil ke-99 dari `amount` data train dan catat nilainya).
   - **Eksperimen B (XGBoost Fitur Mentah):** Fitur bawaan (`step`, `type_encoded`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`). Bandingkan langsung dua strategi imbalance dengan 3-fold TimeSeriesSplit CV pada data train lalu evaluasi di test set:
     - B1: XGBoost + SMOTE (`sampling_strategy=0.1` hanya di dalam fold training)
     - B2: XGBoost + `scale_pos_weight` (`n_neg / n_pos`)
     Pilih strategi terbaik berdasarkan PR-AUC dan F1-Score.
   - **Eksperimen C (XGBoost Fitur Rekayasa Matematika Keuangan):** Latih XGBoost pada fitur mentah + seluruh fitur rekayasa matematika keuangan menggunakan strategi imbalance terbaik dari Eksperimen B. Simpan model ini sebagai model utama produksi di `models/xgb_fraud_engineered.joblib`.
   - **Eksperimen D (Autoencoder Tak Terawasi):** Latih Autoencoder hanya pada transaksi normal (`isFraud == 0`, 200k sampel train). Hitung reconstruction error (MSE) pada seluruh test set. Tentukan threshold anomali pada persentil ke-99 error data validasi normal (dan evaluasi PR-AUC dari skor MSE).
   - **Uji Generalisasi Eksternal (Dataset Credit Card Fraud ULB):** Lakukan stratified split 80:20 pada `creditcard.csv`, latih arsitektur XGBoost (`scale_pos_weight`) + bandingkan dengan Autoencoder, simpan metrik PR-AUC, Recall, Precision, F1, dan FPR ke `results_summary.json`.

5. Evaluasi Sensitif Biaya (Expected Loss) & Explainable AI (SHAP) — `src/04_cost_and_shap.py`:
   - Gunakan kerangka Expected Loss dalam satuan Rupiah (asumsikan 1 unit nominal PaySim = Rp 1 atau konversi jelas yang dicatat transparan di JSON; agar realistis dengan nominal PaySim rata-rata ~180.000, anggap langsung dalam satuan IDR/Rp, atau kalikan faktor yang jelas dan konsisten).
   - Definisikan asumsi biaya dasar (baseline assumption) dan jalankan **analisis sensitivitas** terhadap minimal 3 skenario biaya:
     - `LGD` (Loss Given Default / proporsi dana tidak kembali jika fraud lolos): misal 0.8 (uji sensitivitas: 0.6, 0.8, 1.0)
     - `C_FP` (biaya operasional investigasi + friksi keluhan nasabah per 1 False Positive): misal Rp 50.000 (uji sensitivitas: Rp 25.000, Rp 50.000, Rp 150.000)
   - Hitung kurva **Net Loss Saved (Rp)** vs **Classification Threshold** (0.05 hingga 0.95) untuk Eksperimen C, bandingkan dengan threshold bawaan 0.5 dan dengan Eksperimen A (Rule-Based). Temukan threshold optimal secara ekonomi dan simpan ke `models/config.json`.
   - Hitung nilai **SHAP** (`shap.TreeExplainer`) pada 2.000 sampel representatif test set (memuat semua/sebagian besar kasus fraud + sampel non-fraud).
   - Simpan grafik PNG 300 DPI ke `outputs/figures/`:
     1. `01_eda_class_distribution.png` (Distribusi jenis transaksi & extreme class imbalance)
     2. `02_benford_law.png` (Distribusi digit pertama Benford teoritis vs non-fraud vs fraud)
     3. `03_pr_curves_comparison.png` (Kurva Precision-Recall perbandingan Eksperimen A, B1, B2, C, D)
     4. `04_confusion_matrices.png` (Grid Confusion Matrix Eksperimen A, B terbaik, C, D)
     5. `05_cost_sensitivity_curve.png` (Kurva Net Loss Saved vs Threshold & perbandingan biaya dengan Rule-Based)
     6. `06_shap_summary.png` (SHAP Beeswarm/Summary Plot global fitur Eksperimen C)
     7. `07_shap_bar_importance.png` (SHAP Mean Absolute Bar Plot)
     8. `08_shap_single_fraud_waterfall.png` (Contoh Waterfall Plot SHAP untuk 1 transaksi fraud nyata)

6. REST API (FastAPI) & Dashboard Pemantauan (Streamlit):
   - `api/main.py`:
     - Endpoint `GET /health`
     - Endpoint `POST /predict` menerima payload transaksi (termasuk identitas sintetis nama & rekening), otomatis menjalankan fitur rekayasa + prediksi model Eksperimen C menggunakan threshold optimal biaya + menghasilkan Top-5 atribusi SHAP dalam bahasa Indonesia yang mudah dipahami analis + menerapkan masking & pseudonimisasi UU PDP pada response.
     - Swagger UI aktif otomatis di `http://127.0.0.1:8000/docs`.
   - `dashboard/app.py`:
     - Terhubung ke FastAPI (`http://127.0.0.1:8000/predict`), dengan fallback otomatis jika user belum menyalakan API atau tombol cek status koneksi API.
     - Memiliki 2 tab/mode:
       (a) **Simulasi Aliran Transaksi Real-Time**: memutar sampel transaksi uji (campuran sah & fraud dari `models/sample_stream.csv`), menampilkan KPI real-time (Total Transaksi Dipantau, Fraud Terdeteksi, Tingkat Peringatan, **Total Potential Loss Saved (Rp)**), tabel transaksi dengan **identitas tersensor otomatis (UU PDP)**, dan panel detail transaksi terpilih lengkap dengan **grafik kontribusi SHAP per transaksi** serta penjelasan bahasa analis.
       (b) **Uji Manual Transaksi & Ringkasan Eksperimen**: form input manual transaksi untuk demo uji langsung + ringkasan perbandingan Eksperimen A–D dan kurva biaya.

7. Kontrak Output Akhir:
   - Pastikan `outputs/results_summary.json` menyimpan seluruh angka secara lengkap (jumlah baris mentah/terfilter, jumlah train/test, hasil uji Benford, metrik lengkap A/B1/B2/C/D, metrik ULB, threshold optimal & Net Loss Saved Rp untuk semua skenario sensitivitas vs Rule-Based, top 5 fitur SHAP, contoh masking PII).
   - Sertakan `README.md` dengan instruksi singkat cara menjalankan FastAPI dan Streamlit secara lokal.

KERJAKAN SECARA BERTAHAP. Mulai dulu dengan FASE 1: cek versi Python, buat struktur folder & `requirements.txt`, instal dependensi, lalu jalankan `01_eda_and_privacy.py` dan `02_feature_engineering.py`. Laporkan ringkasan hasilnya dan tunggu konfirmasiku sebelum lanjut ke Fase 2.