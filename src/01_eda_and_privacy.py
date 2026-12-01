"""EDA awal dataset PaySim, uji Hukum Benford, dan sampel masking PII (UU PDP No. 27/2022)."""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import chisquare

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.privacy_utils import apply_uupdp_privacy
from src.plot_utils import (
    get_font,
    render_grouped_bar_png,
    render_table_png,
    save_png_300dpi,
)

PAYSIM_PATH = ROOT_DIR / "Dataset" / "paysim" / "PS_20174392719_1491204439457_log.csv"
ULB_PATH = ROOT_DIR / "Dataset" / "Credit Card Fraud ULB" / "creditcard.csv"
OUTPUT_JSON = ROOT_DIR / "outputs" / "results_summary.json"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def load_or_init_summary() -> dict:
    if OUTPUT_JSON.exists():
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_summary(summary: dict) -> None:
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def compute_first_digit(amounts: np.ndarray) -> np.ndarray:
    """Ekstrak digit pertama non-nol (1..9) dari array nominal transaksi secara vectorized."""
    valid = amounts[amounts > 0]
    exponents = np.floor(np.log10(valid))
    first_digits = np.floor(valid / (10.0 ** exponents)).astype(np.int32)
    return np.clip(first_digits, 1, 9)


def benford_analysis(df_filtered: pd.DataFrame) -> dict:
    """Menjalankan uji Benford's Law (Chi-Square & MAD) pada transaksi non-fraud vs fraud."""
    digits = np.arange(1, 10)
    theoretical_probs = np.log10(1.0 + 1.0 / digits)

    non_fraud_amounts = df_filtered.loc[df_filtered["isFraud"] == 0, "amount"].to_numpy(dtype=np.float64)
    fraud_amounts = df_filtered.loc[df_filtered["isFraud"] == 1, "amount"].to_numpy(dtype=np.float64)

    nf_digits = compute_first_digit(non_fraud_amounts)
    fr_digits = compute_first_digit(fraud_amounts)

    nf_counts = np.bincount(nf_digits, minlength=10)[1:10]
    fr_counts = np.bincount(fr_digits, minlength=10)[1:10]

    nf_probs = nf_counts / nf_counts.sum()
    fr_probs = fr_counts / fr_counts.sum()

    nf_chi2, nf_pval = chisquare(f_obs=nf_counts, f_exp=theoretical_probs * nf_counts.sum())
    fr_chi2, fr_pval = chisquare(f_obs=fr_counts, f_exp=theoretical_probs * fr_counts.sum())

    nf_mad = float(np.mean(np.abs(nf_probs - theoretical_probs)))
    fr_mad = float(np.mean(np.abs(fr_probs - theoretical_probs)))

    render_grouped_bar_png(
        title="Uji Hukum Benford (Benford's Law): Transaksi Sah vs Fraud (PaySim)",
        x_labels=[str(d) for d in digits],
        series=[
            ("Benford Teoritis", theoretical_probs * 100.0, "#2C3E50"),
            (f"Non-Fraud (MAD={nf_mad:.4f})", nf_probs * 100.0, "#2980B9"),
            (f"Fraud (MAD={fr_mad:.4f})", fr_probs * 100.0, "#E74C3C"),
        ],
        y_label="Proporsi (%)",
        x_label="Digit Pertama Non-Nol (1-9)",
        out_path=FIGURES_DIR / "02_benford_law.png",
    )

    return {
        "digits": [int(d) for d in digits],
        "theoretical_probs": [round(float(p), 6) for p in theoretical_probs],
        "non_fraud_probs": [round(float(p), 6) for p in nf_probs],
        "fraud_probs": [round(float(p), 6) for p in fr_probs],
        "non_fraud_chi2": float(nf_chi2),
        "non_fraud_pvalue": float(nf_pval),
        "non_fraud_mad": round(nf_mad, 6),
        "fraud_chi2": float(fr_chi2),
        "fraud_pvalue": float(fr_pval),
        "fraud_mad": round(fr_mad, 6),
    }


def plot_eda_distribution(type_stats: pd.DataFrame, total_rows: int, total_fraud: int) -> None:
    """Membuat grafik 01_eda_class_distribution.png (300 DPI) dengan Pillow."""
    width, height = 3200, 1500
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    title_font = get_font(42, bold=True)
    sub_font = get_font(32, bold=True)
    lbl_font = get_font(22, bold=False)

    draw.text((100, 45), "EDA PaySim: Distribusi Tipe Transaksi & Extreme Class Imbalance", fill="#1A252F", font=title_font)

    # Panel kiri: Distribusi tipe transaksi
    l1, t1, r1, b1 = 160, 210, 1620, 1300
    draw.text((l1 + 120, 145), "Distribusi Tipe Transaksi (Mentah)", fill="#2C3E50", font=sub_font)
    draw.line([l1, t1, l1, b1], fill="#2C3E50", width=4)
    draw.line([l1, b1, r1, b1], fill="#2C3E50", width=4)

    max_cnt = float(type_stats["count"].max()) * 1.15
    types = list(type_stats.index)
    n_t = len(types)
    slot_w = (r1 - l1) / max(1, n_t)
    for i, t_name in enumerate(types):
        cnt = int(type_stats.loc[t_name, "count"])
        fr = int(type_stats.loc[t_name, "fraud_count"])
        bh = int((cnt / max_cnt) * (b1 - t1))
        bx0 = int(l1 + i * slot_w + slot_w * 0.18)
        bx1 = int(bx0 + slot_w * 0.64)
        by0 = b1 - bh
        color = "#E74C3C" if t_name in ("TRANSFER", "CASH_OUT") else "#95A5A6"
        draw.rectangle([bx0, by0, bx1, b1], fill=color, outline="#2C3E50")
        draw.text((bx0, by0 - 58), f"{cnt:,}\n(F:{fr:,})", fill="#2C3E50", font=lbl_font)
        draw.text((bx0 + 10, b1 + 20), str(t_name), fill="#2C3E50", font=lbl_font)

    # Panel kanan: Extreme Class Imbalance (Log10 Scale)
    l2, t2, r2, b2 = 1860, 210, 3040, 1300
    draw.text((l2 + 120, 145), "Extreme Class Imbalance (Skala Log10)", fill="#2C3E50", font=sub_font)
    draw.line([l2, t2, l2, b2], fill="#2C3E50", width=4)
    draw.line([l2, b2, r2, b2], fill="#2C3E50", width=4)

    non_fraud = total_rows - total_fraud
    vals = [("Non-Fraud (0)", non_fraud, "#2980B9"), ("Fraud (1)", total_fraud, "#E74C3C")]
    max_log = math.log10(max(1, non_fraud)) * 1.12
    slot_w2 = (r2 - l2) / 2
    for i, (lbl, val, col) in enumerate(vals):
        lval = math.log10(max(1, val))
        bh = int((lval / max_log) * (b2 - t2))
        bx0 = int(l2 + i * slot_w2 + slot_w2 * 0.25)
        bx1 = int(bx0 + slot_w2 * 0.50)
        by0 = b2 - bh
        pct = (val / total_rows) * 100.0
        draw.rectangle([bx0, by0, bx1, b2], fill=col, outline="#2C3E50")
        draw.text((bx0, by0 - 58), f"{val:,}\n({pct:.3f}%)", fill="#2C3E50", font=lbl_font)
        draw.text((bx0 + 20, b2 + 20), lbl, fill="#2C3E50", font=lbl_font)

    save_png_300dpi(img, FIGURES_DIR / "01_eda_class_distribution.png")


def generate_privacy_evidence(df_sample: pd.DataFrame) -> list:
    """Membuat 5 contoh bukti masking & pseudonimisasi UU PDP + menyimpan tabel PNG 300 DPI."""
    evidence = []
    for _, row in df_sample.head(5).iterrows():
        orig_pdp = apply_uupdp_privacy(row["nameOrig"])
        dest_pdp = apply_uupdp_privacy(row["nameDest"])
        evidence.append({
            "step": int(row["step"]),
            "type": str(row["type"]),
            "amount": float(row["amount"]),
            "orig_id": orig_pdp["raw_id"],
            "orig_raw_name": orig_pdp["raw_name"],
            "orig_masked_name": orig_pdp["masked_name"],
            "orig_raw_account": orig_pdp["raw_account"],
            "orig_masked_account": orig_pdp["masked_account"],
            "orig_pseudonym_sha256": orig_pdp["pseudonym_hash"],
            "dest_id": dest_pdp["raw_id"],
            "dest_masked_name": dest_pdp["masked_name"],
            "dest_masked_account": dest_pdp["masked_account"],
            "dest_pseudonym_sha256": dest_pdp["pseudonym_hash"],
        })

    headers = [
        "ID Asli (Orig)",
        "Nama Sintetis (Sebelum)",
        "Nama Tersensor (Sesudah)",
        "Rekening (Sebelum)",
        "Rekening (Sesudah)",
        "Pseudonym (Salted SHA-256)",
    ]
    rows = [
        [
            e["orig_id"],
            e["orig_raw_name"],
            e["orig_masked_name"],
            e["orig_raw_account"],
            e["orig_masked_account"],
            e["orig_pseudonym_sha256"],
        ]
        for e in evidence
    ]
    render_table_png(
        title="Bukti Lapisan Etika Data (UU PDP No. 27 Tahun 2022): Pseudonimisasi & Masking PII",
        headers=headers,
        rows=rows,
        out_path=FIGURES_DIR / "01_privacy_masking_table.png",
    )
    return evidence


def main():
    t0 = time.time()
    print("=" * 60)
    print("01_eda_and_privacy.py")
    print("=" * 60)

    if not PAYSIM_PATH.exists():
        raise FileNotFoundError(f"Dataset PaySim tidak ditemukan di: {PAYSIM_PATH}")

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
    print(f"[1/4] Membaca PaySim dari {PAYSIM_PATH} ...")
    df = pd.read_csv(PAYSIM_PATH, dtype=dtypes)
    total_rows = int(len(df))
    total_fraud = int(df["isFraud"].sum())
    fraud_pct = (total_fraud / total_rows) * 100.0

    print(f"      Total baris mentah: {total_rows:,} | Fraud: {total_fraud:,} ({fraud_pct:.4f}%)")

    type_grp = df.groupby("type", observed=False)["isFraud"].agg(count="count", fraud_count="sum")
    type_grp["pct_of_total"] = (type_grp["count"] / total_rows) * 100.0
    type_grp["fraud_rate_pct"] = (type_grp["fraud_count"] / type_grp["count"]) * 100.0
    print("\nDistribusi tipe transaksi (sebelum filter):")
    print(type_grp)

    print("\n[2/4] Membuat grafik EDA (01_eda_class_distribution.png) ...")
    plot_eda_distribution(type_grp, total_rows, total_fraud)

    df_filtered = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()
    filtered_rows = int(len(df_filtered))
    filtered_fraud = int(df_filtered["isFraud"].sum())
    print(f"      Setelah filter TRANSFER & CASH_OUT: {filtered_rows:,} baris (Fraud: {filtered_fraud:,})")

    print("[3/4] Menjalankan uji Benford's Law & membuat 02_benford_law.png ...")
    benford_res = benford_analysis(df_filtered)
    print(f"      Benford MAD Non-Fraud: {benford_res['non_fraud_mad']:.6f} | Fraud: {benford_res['fraud_mad']:.6f}")

    print("[4/4] Menerapkan lapisan etika UU PDP & membuat 01_privacy_masking_table.png ...")
    sample_for_pdp = pd.concat([
        df_filtered[df_filtered["isFraud"] == 1].head(3),
        df_filtered[df_filtered["isFraud"] == 0].head(2),
    ])
    privacy_evidence = generate_privacy_evidence(sample_for_pdp)

    ulb_rows = None
    ulb_fraud = None
    if ULB_PATH.exists():
        ulb_df = pd.read_csv(ULB_PATH, usecols=["Class"])
        ulb_rows = int(len(ulb_df))
        ulb_fraud = int(ulb_df["Class"].sum())

    summary = load_or_init_summary()
    summary["dataset_stats"] = {
        "paysim_raw_rows": total_rows,
        "paysim_raw_fraud_count": total_fraud,
        "paysim_raw_fraud_pct": round(fraud_pct, 6),
        "paysim_filtered_rows": filtered_rows,
        "paysim_filtered_fraud_count": filtered_fraud,
        "paysim_filtered_fraud_pct": round((filtered_fraud / filtered_rows) * 100.0, 6),
        "paysim_type_distribution": {
            str(idx): {
                "count": int(r["count"]),
                "fraud_count": int(r["fraud_count"]),
                "pct_of_total": round(float(r["pct_of_total"]), 4),
                "fraud_rate_pct": round(float(r["fraud_rate_pct"]), 4),
            }
            for idx, r in type_grp.iterrows()
        },
        "ulb_rows": ulb_rows,
        "ulb_fraud_count": ulb_fraud,
    }
    summary["benford_law"] = benford_res
    summary["privacy_uupdp_evidence"] = privacy_evidence
    save_summary(summary)

    elapsed = time.time() - t0
    print(f"\nSelesai 01_eda_and_privacy.py dalam {elapsed:.2f} detik.")
    print(f"Ringkasan disimpan ke: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
