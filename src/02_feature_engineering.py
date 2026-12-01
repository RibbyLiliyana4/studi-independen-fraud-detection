"""Temporal split 80:20 dan rekayasa fitur matematika keuangan untuk dataset PaySim."""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

PAYSIM_PATH = ROOT_DIR / "Dataset" / "paysim" / "PS_20174392719_1491204439457_log.csv"
MODELS_DIR = ROOT_DIR / "models"
OUTPUT_JSON = ROOT_DIR / "outputs" / "results_summary.json"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def compute_first_digit_series(amounts: np.ndarray) -> np.ndarray:
    """Ekstrak digit pertama non-nol (1..9), atau 0 jika amount <= 0."""
    out = np.zeros(len(amounts), dtype=np.int8)
    mask = amounts > 0
    valid = amounts[mask].astype(np.float64)
    exponents = np.floor(np.log10(valid))
    digits = np.floor(valid / (10.0 ** exponents)).astype(np.int8)
    out[mask] = np.clip(digits, 1, 9)
    return out


def compute_causal_dest_velocity_24h(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Menghitung jumlah & total nominal transaksi pada rekening tujuan (`nameDest`)
    dalam jendela 24 jam ke belakang secara kausal (hanya transaksi sebelumnya, tanpa future leakage).
    Menggunakan np.lexsort + np.searchsorted sehingga O(N log N) dalam C (~0.5 detik untuk 2.77M baris).
    """
    n = len(df)
    orig_order = np.arange(n, dtype=np.int32)
    dest_codes, _ = pd.factorize(df["nameDest"], sort=False)
    dest_codes = dest_codes.astype(np.int64)
    steps = df["step"].to_numpy(dtype=np.int64)
    amounts = df["amount"].to_numpy(dtype=np.float64)

    # Urutkan berdasarkan (dest_codes, step, orig_order)
    sort_idx = np.lexsort((orig_order, steps, dest_codes))
    s_dest = dest_codes[sort_idx]
    s_step = steps[sort_idx]
    s_amt = amounts[sort_idx]

    # Kunci komposit monoton: (dest_code << 16) + step
    keys = (s_dest << 16) + s_step
    target_steps = np.maximum(0, s_step - 24)
    target_keys = (s_dest << 16) + target_steps

    # Indeks awal jendela 24 jam pada array terurut
    j_start = np.searchsorted(keys, target_keys, side="left")
    pos = np.arange(n, dtype=np.int64)
    j_start = np.minimum(j_start, pos)

    prefix_amt = np.empty(n + 1, dtype=np.float64)
    prefix_amt[0] = 0.0
    np.cumsum(s_amt, out=prefix_amt[1:])

    s_vel_count = (pos - j_start).astype(np.int32)
    s_vel_amt = (prefix_amt[pos] - prefix_amt[j_start]).astype(np.float32)

    # Kembalikan ke urutan baris asli
    vel_count = np.empty(n, dtype=np.int32)
    vel_amt = np.empty(n, dtype=np.float32)
    vel_count[sort_idx] = s_vel_count
    vel_amt[sort_idx] = s_vel_amt

    return vel_count, vel_amt


def main():
    t0 = time.time()
    print("=" * 60)
    print("02_feature_engineering.py")
    print("=" * 60)

    dtypes = {
        "step": "int32",
        "type": "category",
        "amount": "float32",
        "nameOrig": "object",
        "oldbalanceOrg": "float32",
        "newbalanceOrig": "float32",
        "nameDest": "object",
        "oldbalanceDest": "float32",
        "newbalanceDest": "float32",
        "isFraud": "int8",
        "isFlaggedFraud": "int8",
    }
    print(f"[1/5] Membaca & memfilter PaySim (TRANSFER & CASH_OUT)...")
    df = pd.read_csv(PAYSIM_PATH, dtype=dtypes)
    df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()

    # Urutkan secara stabil berdasarkan step agar urutan temporal terjaga
    df.sort_values("step", kind="mergesort", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"      Baris terfilter: {len(df):,} | Fraud: {int(df['isFraud'].sum()):,}")

    print("[2/5] Menghitung fitur matematika keuangan & kecepatan kausal 24 jam...")
    df["type_encoded"] = (df["type"] == "TRANSFER").astype(np.int8)
    df["errorBalanceOrig"] = (df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]).astype(np.float32)
    df["errorBalanceDest"] = (df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]).astype(np.float32)
    df["drain_ratio_orig"] = (df["amount"] / (df["oldbalanceOrg"] + np.float32(1e-6))).astype(np.float32)
    df["is_orig_drained"] = (df["newbalanceOrig"] == 0).astype(np.int8)

    vel_count, vel_amt = compute_causal_dest_velocity_24h(df)
    df["dest_velocity_count_24h"] = vel_count
    df["dest_velocity_amount_24h"] = vel_amt

    df["first_digit"] = compute_first_digit_series(df["amount"].to_numpy())

    print("[3/5] Melakukan Temporal Split (80% awal train, 20% akhir test berdasarkan step)...")
    split_step = int(df["step"].quantile(0.80))
    train_mask = df["step"] <= split_step
    test_mask = df["step"] > split_step

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    # Hitung benford_deviation HANYA dari data train untuk mencegah leakage
    digits = np.arange(1, 10)
    theoretical = np.log10(1.0 + 1.0 / digits)
    train_digits = train_df["first_digit"].to_numpy()
    train_digits_valid = train_digits[train_digits > 0]
    counts = np.bincount(train_digits_valid, minlength=10)[1:10]
    empirical_train = counts / counts.sum()
    dev_lookup = np.zeros(10, dtype=np.float32)
    dev_lookup[1:10] = np.abs(empirical_train - theoretical).astype(np.float32)

    train_df["benford_deviation"] = dev_lookup[train_df["first_digit"].to_numpy()]
    test_df["benford_deviation"] = dev_lookup[test_df["first_digit"].to_numpy()]

    print(f"      Split step <= {split_step}:")
    print(f"      Train: {len(train_df):,} baris (Fraud: {int(train_df['isFraud'].sum()):,}, {train_df['isFraud'].mean()*100:.4f}%)")
    print(f"      Test : {len(test_df):,} baris (Fraud: {int(test_df['isFraud'].sum()):,}, {test_df['isFraud'].mean()*100:.4f}%)")

    raw_features = [
        "step", "type_encoded", "amount",
        "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest",
    ]
    engineered_features = raw_features + [
        "errorBalanceOrig", "errorBalanceDest",
        "drain_ratio_orig", "is_orig_drained",
        "dest_velocity_count_24h", "dest_velocity_amount_24h",
        "first_digit", "benford_deviation",
    ]

    print("[4/5] Menyimpan sample_stream.csv untuk dashboard & processed_data.joblib...")
    # Ambil 500 sampel representatif dari test_df (100 fraud + 400 non-fraud) untuk simulasi stream
    test_fraud = test_df[test_df["isFraud"] == 1]
    test_normal = test_df[test_df["isFraud"] == 0]
    n_fraud_sample = min(100, len(test_fraud))
    n_normal_sample = min(400, len(test_normal))
    sample_stream = pd.concat([
        test_fraud.sample(n=n_fraud_sample, random_state=42),
        test_normal.sample(n=n_normal_sample, random_state=42),
    ]).sort_values("step", kind="mergesort")
    sample_stream.to_csv(MODELS_DIR / "sample_stream.csv", index=False)

    # Simpan dataset terproses dalam format ringkas untuk Fase 2
    payload = {
        "X_train": train_df[engineered_features],
        "y_train": train_df["isFraud"].to_numpy(dtype=np.int8),
        "X_test": test_df[engineered_features],
        "y_test": test_df["isFraud"].to_numpy(dtype=np.int8),
        "raw_features": raw_features,
        "engineered_features": engineered_features,
        "split_step": split_step,
        "benford_dev_lookup": dev_lookup.tolist(),
    }
    joblib.dump(payload, MODELS_DIR / "processed_data.joblib", compress=3)

    print("[5/5] Memperbarui outputs/results_summary.json...")
    summary = {}
    if OUTPUT_JSON.exists():
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            summary = json.load(f)

    summary["temporal_split"] = {
        "split_step": split_step,
        "min_step_train": int(train_df["step"].min()),
        "max_step_train": int(train_df["step"].max()),
        "min_step_test": int(test_df["step"].min()),
        "max_step_test": int(test_df["step"].max()),
        "train_rows": int(len(train_df)),
        "train_fraud_count": int(train_df["isFraud"].sum()),
        "train_fraud_pct": round(float(train_df["isFraud"].mean() * 100.0), 6),
        "test_rows": int(len(test_df)),
        "test_fraud_count": int(test_df["isFraud"].sum()),
        "test_fraud_pct": round(float(test_df["isFraud"].mean() * 100.0), 6),
        "raw_features": raw_features,
        "engineered_features": engineered_features,
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    print(f"\nSelesai 02_feature_engineering.py dalam {elapsed:.2f} detik.")


if __name__ == "__main__":
    main()
