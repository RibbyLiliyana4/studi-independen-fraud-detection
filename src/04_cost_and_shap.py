"""Evaluasi sensitif biaya (Expected Loss & Net Loss Saved), analisis TreeSHAP, dan rendering grafik."""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.plot_utils import (
    render_confusion_matrices_grid,
    render_horizontal_bar_png,
    render_multi_line_png,
    render_shap_beeswarm_png,
)

MODELS_DIR = ROOT_DIR / "models"
OUTPUT_JSON = ROOT_DIR / "outputs" / "results_summary.json"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def compute_net_loss_saved(
    y_true: np.ndarray,
    amounts: np.ndarray,
    y_pred: np.ndarray,
    lgd: float,
    c_fp: float,
) -> dict:
    """Menghitung Expected Loss & Net Loss Saved (Rp)."""
    fraud_mask = y_true == 1
    normal_mask = y_true == 0
    tp_mask = fraud_mask & (y_pred == 1)
    fn_mask = fraud_mask & (y_pred == 0)
    fp_mask = normal_mask & (y_pred == 1)

    gross_fraud_exposure = float(lgd * np.sum(amounts[fraud_mask], dtype=np.float64))
    fraud_prevented = float(lgd * np.sum(amounts[tp_mask], dtype=np.float64))
    fraud_missed_loss = float(lgd * np.sum(amounts[fn_mask], dtype=np.float64))
    fp_count = int(np.sum(fp_mask))
    fp_operational_cost = float(fp_count * c_fp)
    net_loss_saved = fraud_prevented - fp_operational_cost

    return {
        "gross_fraud_exposure_rp": round(gross_fraud_exposure, 2),
        "fraud_prevented_rp": round(fraud_prevented, 2),
        "fraud_missed_loss_rp": round(fraud_missed_loss, 2),
        "fp_count": fp_count,
        "fp_operational_cost_rp": round(fp_operational_cost, 2),
        "net_loss_saved_rp": round(net_loss_saved, 2),
    }


def downsample_pr_curve(y_true: np.ndarray, y_score: np.ndarray, max_pts: int = 200):
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    if len(prec) > max_pts:
        idx = np.linspace(0, len(prec) - 1, max_pts, dtype=int)
        prec, rec = prec[idx], rec[idx]
    return rec.tolist(), prec.tolist()


def main():
    t0 = time.time()
    print("=" * 60)
    print("04_cost_and_shap.py")
    print("=" * 60)

    print("[1/5] Memuat data terproses, skor tes, dan model Eksperimen C...")
    data = joblib.load(MODELS_DIR / "processed_data.joblib")
    scores = joblib.load(MODELS_DIR / "test_scores.joblib")
    model_c = joblib.load(MODELS_DIR / "xgb_fraud_engineered.joblib")

    X_test_df = data["X_test"]
    y_test = scores["y_test"]
    amounts_test = X_test_df["amount"].to_numpy(dtype=np.float64)
    engineered_features = data["engineered_features"]
    benford_dev_lookup = data["benford_dev_lookup"]

    y_score_c = scores["y_score_c"]
    y_pred_a = scores["y_pred_a"]

    # --- Kurva Precision-Recall & Confusion Matrix ---
    print("[2/5] Membuat 03_pr_curves_comparison.png & 04_confusion_matrices.png...")
    rec_a, pre_a = downsample_pr_curve(y_test, scores["y_score_a"])
    rec_b1, pre_b1 = downsample_pr_curve(y_test, scores["y_score_b1"])
    rec_b2, pre_b2 = downsample_pr_curve(y_test, scores["y_score_b2"])
    rec_c, pre_c = downsample_pr_curve(y_test, y_score_c)
    rec_d, pre_d = downsample_pr_curve(y_test, scores["y_score_d"])

    ap_a = average_precision_score(y_test, scores["y_score_a"])
    ap_b1 = average_precision_score(y_test, scores["y_score_b1"])
    ap_b2 = average_precision_score(y_test, scores["y_score_b2"])
    ap_c = average_precision_score(y_test, y_score_c)
    ap_d = average_precision_score(y_test, scores["y_score_d"])

    render_multi_line_png(
        title="Perbandingan Kurva Precision-Recall (Eksperimen A, B1, B2, C, D)",
        curves=[
            (f"Exp C: XGB Engineered (AP={ap_c:.4f})", rec_c, pre_c, "#1E8449"),
            (f"Exp B1: XGB Raw + SMOTE (AP={ap_b1:.4f})", rec_b1, pre_b1, "#2980B9"),
            (f"Exp B2: XGB Raw + SPW (AP={ap_b2:.4f})", rec_b2, pre_b2, "#8E44AD"),
            (f"Exp D: Autoencoder (AP={ap_d:.4f})", rec_d, pre_d, "#D35400"),
            (f"Exp A: Rule-Based (AP={ap_a:.4f})", rec_a, pre_a, "#7F8C8D"),
        ],
        x_label="Recall",
        y_label="Precision",
        out_path=FIGURES_DIR / "03_pr_curves_comparison.png",
    )

    with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
        summary = json.load(f)

    exp_pay = summary["experiments_paysim"]
    best_b_key = "exp_b1_xgb_raw_smote" if exp_pay["best_b_strategy"] == "smote" else "exp_b2_xgb_raw_spw"
    best_b_label = "Exp B1 (SMOTE)" if exp_pay["best_b_strategy"] == "smote" else "Exp B2 (SPW)"

    def cm_tuple(label, m):
        return (label, int(m["tn"]), int(m["fp"]), int(m["fn"]), int(m["tp"]))

    render_confusion_matrices_grid(
        matrices=[
            cm_tuple("Exp A: Rule-Based", exp_pay["exp_a_rule_based"]),
            cm_tuple(best_b_label, exp_pay[best_b_key]),
            cm_tuple("Exp C: XGB Engineered", exp_pay["exp_c_xgb_engineered"]),
            cm_tuple("Exp D: Autoencoder", exp_pay["exp_d_autoencoder"]),
        ],
        out_path=FIGURES_DIR / "04_confusion_matrices.png",
    )

    # --- Expected Loss & Sensitivitas Biaya ---
    print("[3/5] Menghitung Expected Loss & analisis sensitivitas (LGD & C_FP)...")
    thresholds = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
    lgd_values = [0.6, 0.8, 1.0]
    cfp_values = [25_000, 50_000, 150_000]

    # Skenario dasar: LGD=0.8, C_FP=50.000
    base_lgd, base_cfp = 0.8, 50_000
    curve_base = []
    for th in thresholds:
        res = compute_net_loss_saved(y_test, amounts_test, (y_score_c >= th).astype(np.int8), base_lgd, base_cfp)
        res["threshold"] = th
        curve_base.append(res)

    best_base = max(curve_base, key=lambda x: x["net_loss_saved_rp"])
    default_05 = compute_net_loss_saved(y_test, amounts_test, (y_score_c >= 0.5).astype(np.int8), base_lgd, base_cfp)
    rule_based_base = compute_net_loss_saved(y_test, amounts_test, y_pred_a, base_lgd, base_cfp)

    # Analisis sensitivitas 3x3 skenario
    sensitivity_results = []
    for lgd in lgd_values:
        for c_fp in cfp_values:
            best_sc = None
            for th in thresholds:
                r = compute_net_loss_saved(y_test, amounts_test, (y_score_c >= th).astype(np.int8), lgd, c_fp)
                r["threshold"] = th
                if best_sc is None or r["net_loss_saved_rp"] > best_sc["net_loss_saved_rp"]:
                    best_sc = r
            rb_sc = compute_net_loss_saved(y_test, amounts_test, y_pred_a, lgd, c_fp)
            sensitivity_results.append({
                "lgd": lgd,
                "c_fp_rp": c_fp,
                "optimal_threshold": best_sc["threshold"],
                "exp_c_net_loss_saved_rp": best_sc["net_loss_saved_rp"],
                "exp_c_fp_count": best_sc["fp_count"],
                "exp_a_rule_based_net_loss_saved_rp": rb_sc["net_loss_saved_rp"],
                "incremental_gain_vs_rule_based_rp": round(
                    best_sc["net_loss_saved_rp"] - rb_sc["net_loss_saved_rp"], 2
                ),
            })

    # Plot 05_cost_sensitivity_curve.png (dalam Miliar Rp agar mudah dibaca)
    curve_lgd06 = [
        compute_net_loss_saved(y_test, amounts_test, (y_score_c >= th).astype(np.int8), 0.6, 50_000)["net_loss_saved_rp"] / 1e9
        for th in thresholds
    ]
    curve_lgd08 = [x["net_loss_saved_rp"] / 1e9 for x in curve_base]
    curve_lgd10 = [
        compute_net_loss_saved(y_test, amounts_test, (y_score_c >= th).astype(np.int8), 1.0, 50_000)["net_loss_saved_rp"] / 1e9
        for th in thresholds
    ]

    render_multi_line_png(
        title="Kurva Sensitivitas Biaya: Net Loss Saved (Miliar Rp) vs Threshold",
        curves=[
            ("Exp C (LGD=1.0, C_FP=50rb)", thresholds, curve_lgd10, "#1E8449"),
            ("Exp C Baseline (LGD=0.8, C_FP=50rb)", thresholds, curve_lgd08, "#2980B9"),
            ("Exp C (LGD=0.6, C_FP=50rb)", thresholds, curve_lgd06, "#8E44AD"),
        ],
        x_label="Classification Threshold",
        y_label="Net Loss Saved (Miliar Rp)",
        y_fmt="{:.2f}M",
        x_fmt="{:.2f}",
        hlines=[
            ("Exp A Rule-Based (LGD=0.8, C_FP=50rb)", rule_based_base["net_loss_saved_rp"] / 1e9, "#E74C3C"),
        ],
        out_path=FIGURES_DIR / "05_cost_sensitivity_curve.png",
    )

    # Simpan models/config.json
    config_payload = {
        "currency": "IDR (1 unit nominal PaySim = Rp 1)",
        "baseline_lgd": base_lgd,
        "baseline_c_fp_rp": base_cfp,
        "optimal_threshold": best_base["threshold"],
        "default_threshold": 0.5,
        "engineered_features": engineered_features,
        "benford_dev_lookup": benford_dev_lookup,
    }
    with open(MODELS_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, ensure_ascii=False)

    print(f"      Optimal Threshold (Baseline): {best_base['threshold']} | Net Loss Saved: Rp {best_base['net_loss_saved_rp']:,.0f}")
    print(f"      Rule-Based (Exp A)            : Net Loss Saved: Rp {rule_based_base['net_loss_saved_rp']:,.0f}")

    # --- SHAP TreeExplainer (2.000 sampel test) ---
    print("[4/5] Menghitung SHAP TreeExplainer pada 2.000 sampel representatif test set...")
    rng = np.random.default_rng(42)
    fraud_idx = np.flatnonzero(y_test == 1)
    normal_idx = np.flatnonzero(y_test == 0)
    sel_fraud = rng.choice(fraud_idx, size=min(500, len(fraud_idx)), replace=False)
    sel_normal = rng.choice(normal_idx, size=min(1500, len(normal_idx)), replace=False)
    sel_idx = np.concatenate([sel_fraud, sel_normal])

    X_shap = X_test_df.iloc[sel_idx][engineered_features].to_numpy(dtype=np.float32)
    booster = model_c.get_booster()
    contribs = booster.predict(xgb.DMatrix(X_shap, feature_names=engineered_features), pred_contribs=True)
    shap_values = contribs[:, :-1]

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    ranked_idx = np.argsort(mean_abs_shap)[::-1]
    top_features = [
        {"feature": engineered_features[i], "mean_abs_shap": round(float(mean_abs_shap[i]), 6)}
        for i in ranked_idx
    ]

    # 06_shap_summary.png
    render_shap_beeswarm_png(
        title="SHAP Summary Plot (Global Feature Impact - Eksperimen C)",
        feature_names=engineered_features,
        shap_values=shap_values,
        feature_values=X_shap,
        out_path=FIGURES_DIR / "06_shap_summary.png",
    )

    # 07_shap_bar_importance.png
    top12_idx = ranked_idx[:12]
    render_horizontal_bar_png(
        title="SHAP Mean Absolute Feature Importance (Top 12)",
        labels=[engineered_features[i] for i in top12_idx],
        values=[float(mean_abs_shap[i]) for i in top12_idx],
        x_label="Mean(|SHAP value|)",
        out_path=FIGURES_DIR / "07_shap_bar_importance.png",
        color_by_sign=False,
    )

    # 08_shap_single_fraud_waterfall.png (ambil 1 transaksi fraud dengan probabilitas tertinggi)
    best_fraud_pos = int(np.argmax(y_score_c[sel_fraud]))
    single_sv = shap_values[best_fraud_pos]
    single_order = np.argsort(np.abs(single_sv))[::-1][:10]
    render_horizontal_bar_png(
        title="SHAP Waterfall Kontribusi Fitur: 1 Transaksi Fraud Nyata",
        labels=[f"{engineered_features[i]}={X_shap[best_fraud_pos, i]:.2f}" for i in single_order],
        values=[float(single_sv[i]) for i in single_order],
        x_label="Kontribusi SHAP ke Skor Fraud (Log-Odds)",
        out_path=FIGURES_DIR / "08_shap_single_fraud_waterfall.png",
        color_by_sign=True,
    )

    # --- Update results_summary.json ---
    print("[5/5] Memperbarui outputs/results_summary.json...")
    summary["cost_analysis"] = {
        "currency_assumption": "1 unit nominal PaySim = Rp 1 (IDR)",
        "baseline_assumption": {"lgd": base_lgd, "c_fp_rp": base_cfp},
        "optimal_threshold_baseline": best_base,
        "default_05_threshold_baseline": default_05,
        "rule_based_exp_a_baseline": rule_based_base,
        "sensitivity_scenarios": sensitivity_results,
    }
    summary["shap_analysis"] = {
        "sample_size": int(len(sel_idx)),
        "fraud_samples": int(len(sel_fraud)),
        "normal_samples": int(len(sel_normal)),
        "top_5_features": top_features[:5],
        "all_features_importance": top_features,
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    print(f"\nSelesai 04_cost_and_shap.py dalam {elapsed:.2f} detik.")


if __name__ == "__main__":
    main()
