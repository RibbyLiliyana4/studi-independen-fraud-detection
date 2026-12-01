"""Training dan evaluasi eksperimen A-D pada PaySim serta uji generalisasi pada dataset ULB."""

import gc
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

MODELS_DIR = ROOT_DIR / "models"
OUTPUT_JSON = ROOT_DIR / "outputs" / "results_summary.json"
ULB_PATH = ROOT_DIR / "Dataset" / "Credit Card Fraud ULB" / "creditcard.csv"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    """Menghitung metrik lengkap evaluasi fraud detection."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "fpr": round(fpr, 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def build_and_train_autoencoder(
    X_normal_scaled: np.ndarray,
    batch_size: int = 1024,
    epochs: int = 15,
    seed: int = 42,
):
    """
    Melatih Autoencoder menggunakan TensorFlow/Keras CPU (jika tersedia),
    atau fallback ke MLPRegressor jika TensorFlow tidak tersedia.
    """
    n_features = X_normal_scaled.shape[1]
    try:
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
        import tensorflow as tf
        tf.random.set_seed(seed)
        from tensorflow import keras
        from tensorflow.keras import layers

        # Bagi 90% train / 10% val normal untuk EarlyStopping & threshold persentil ke-99
        X_tr, X_val = train_test_split(X_normal_scaled, test_size=0.1, random_state=seed)

        inp = keras.Input(shape=(n_features,))
        x = layers.Dense(max(12, n_features // 2), activation="relu")(inp)
        x = layers.Dense(max(6, n_features // 4), activation="relu")(x)
        x = layers.Dense(max(12, n_features // 2), activation="relu")(x)
        out = layers.Dense(n_features, activation="linear")(x)

        ae = keras.Model(inp, out)
        ae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
        ae.fit(
            X_tr, X_tr,
            validation_data=(X_val, X_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=0,
        )
        val_pred = ae.predict(X_val, batch_size=batch_size, verbose=0)
        val_mse = np.mean(np.square(X_val - val_pred), axis=1)
        threshold = float(np.percentile(val_mse, 99))

        def predict_mse(X_scaled: np.ndarray) -> np.ndarray:
            preds = ae.predict(X_scaled, batch_size=batch_size * 2, verbose=0)
            return np.mean(np.square(X_scaled - preds), axis=1).astype(np.float32)

        return predict_mse, threshold, "tensorflow_keras"
    except Exception as exc:
        print(f"      [Info] TensorFlow tidak digunakan ({exc}), fallback ke sklearn MLPRegressor...")
        from sklearn.neural_network import MLPRegressor

        X_tr, X_val = train_test_split(X_normal_scaled, test_size=0.1, random_state=seed)
        mlp = MLPRegressor(
            hidden_layer_sizes=(max(12, n_features // 2), max(6, n_features // 4), max(12, n_features // 2)),
            max_iter=epochs,
            batch_size=batch_size,
            early_stopping=True,
            random_state=seed,
        )
        mlp.fit(X_tr, X_tr)
        val_pred = mlp.predict(X_val)
        val_mse = np.mean(np.square(X_val - val_pred), axis=1)
        threshold = float(np.percentile(val_mse, 99))

        def predict_mse_mlp(X_scaled: np.ndarray) -> np.ndarray:
            preds = mlp.predict(X_scaled)
            return np.mean(np.square(X_scaled - preds), axis=1).astype(np.float32)

        return predict_mse_mlp, threshold, "sklearn_mlp_fallback"


def main():
    t0 = time.time()
    print("=" * 60)
    print("03_train_experiments.py")
    print("=" * 60)

    data = joblib.load(MODELS_DIR / "processed_data.joblib")
    X_train_full = data["X_train"].astype(np.float32)
    y_train = data["y_train"]
    X_test_full = data["X_test"].astype(np.float32)
    y_test = data["y_test"]
    raw_features = data["raw_features"]
    engineered_features = data["engineered_features"]

    del data
    gc.collect()

    print(f"Data dimuat -> Train: {X_train_full.shape}, Test: {X_test_full.shape}")

    # --- Eksperimen A: Rule-Based IF-THEN ---
    print("\n[1/5] Menjalankan Eksperimen A (Rule-Based IF-THEN)...")
    threshold_nominal = float(np.percentile(X_train_full["amount"].to_numpy(), 99))
    rule_cond_test = (
        (X_test_full["amount"].to_numpy() >= threshold_nominal)
        | (
            (X_test_full["oldbalanceOrg"].to_numpy() > 0)
            & (X_test_full["newbalanceOrig"].to_numpy() == 0)
            & (X_test_full["type_encoded"].to_numpy() == 1)
        )
    )
    y_pred_a = rule_cond_test.astype(np.int8)
    y_score_a = y_pred_a.astype(np.float32)
    metrics_a = compute_metrics(y_test, y_pred_a, y_score_a)
    metrics_a["threshold_nominal_p99"] = round(threshold_nominal, 2)
    print(f"      Exp A | PR-AUC={metrics_a['pr_auc']:.4f} | Recall={metrics_a['recall']:.4f} | Prec={metrics_a['precision']:.4f} | F1={metrics_a['f1_score']:.4f} | FPR={metrics_a['fpr']:.4f}")

    # --- Eksperimen B: XGBoost Fitur Mentah (3-Fold TimeSeriesSplit CV) ---
    print("\n[2/5] Menjalankan Eksperimen B1 (SMOTE) & B2 (scale_pos_weight) dengan 3-Fold TimeSeriesSplit...")
    X_train_raw = X_train_full[raw_features].to_numpy(dtype=np.float32)
    X_test_raw = X_test_full[raw_features].to_numpy(dtype=np.float32)

    tscv = TimeSeriesSplit(n_splits=3)
    cv_b1_prauc, cv_b1_f1 = [], []
    cv_b2_prauc, cv_b2_f1 = [], []

    for fold_idx, (tr_idx, val_idx) in enumerate(tscv.split(X_train_raw), start=1):
        X_tr_f, y_tr_f = X_train_raw[tr_idx], y_train[tr_idx]
        X_va_f, y_va_f = X_train_raw[val_idx], y_train[val_idx]

        # B1: SMOTE hanya di dalam fold training
        smote = SMOTE(sampling_strategy=0.1, random_state=42)
        X_tr_sm, y_tr_sm = smote.fit_resample(X_tr_f, y_tr_f)
        clf_b1 = XGBClassifier(
            tree_method="hist", n_jobs=-1, random_state=42,
            n_estimators=150, max_depth=6, learning_rate=0.1, eval_metric="aucpr",
        )
        clf_b1.fit(X_tr_sm, y_tr_sm)
        prob_b1 = clf_b1.predict_proba(X_va_f)[:, 1]
        pred_b1 = (prob_b1 >= 0.5).astype(np.int8)
        cv_b1_prauc.append(average_precision_score(y_va_f, prob_b1))
        cv_b1_f1.append(f1_score(y_va_f, pred_b1, zero_division=0))
        del X_tr_sm, y_tr_sm, clf_b1
        gc.collect()

        # B2: scale_pos_weight
        n_pos_f = max(1, int(y_tr_f.sum()))
        n_neg_f = int(len(y_tr_f) - n_pos_f)
        spw_f = n_neg_f / n_pos_f
        clf_b2 = XGBClassifier(
            tree_method="hist", n_jobs=-1, random_state=42,
            n_estimators=150, max_depth=6, learning_rate=0.1,
            scale_pos_weight=spw_f, eval_metric="aucpr",
        )
        clf_b2.fit(X_tr_f, y_tr_f)
        prob_b2 = clf_b2.predict_proba(X_va_f)[:, 1]
        pred_b2 = (prob_b2 >= 0.5).astype(np.int8)
        cv_b2_prauc.append(average_precision_score(y_va_f, prob_b2))
        cv_b2_f1.append(f1_score(y_va_f, pred_b2, zero_division=0))
        del clf_b2
        gc.collect()
        print(f"      Fold {fold_idx} | B1 PR-AUC={cv_b1_prauc[-1]:.4f} F1={cv_b1_f1[-1]:.4f} | B2 PR-AUC={cv_b2_prauc[-1]:.4f} F1={cv_b2_f1[-1]:.4f}")

    # Latih final B1 & B2 pada seluruh train set & evaluasi di test set
    smote_full = SMOTE(sampling_strategy=0.1, random_state=42)
    X_tr_sm_full, y_tr_sm_full = smote_full.fit_resample(X_train_raw, y_train)
    model_b1 = XGBClassifier(
        tree_method="hist", n_jobs=-1, random_state=42,
        n_estimators=200, max_depth=6, learning_rate=0.1, eval_metric="aucpr",
    )
    model_b1.fit(X_tr_sm_full, y_tr_sm_full)
    y_score_b1 = model_b1.predict_proba(X_test_raw)[:, 1].astype(np.float32)
    y_pred_b1 = (y_score_b1 >= 0.5).astype(np.int8)
    metrics_b1 = compute_metrics(y_test, y_pred_b1, y_score_b1)
    metrics_b1["cv_mean_pr_auc"] = round(float(np.mean(cv_b1_prauc)), 6)
    metrics_b1["cv_mean_f1"] = round(float(np.mean(cv_b1_f1)), 6)
    del X_tr_sm_full, y_tr_sm_full, model_b1
    gc.collect()

    n_pos_train = max(1, int(y_train.sum()))
    n_neg_train = int(len(y_train) - n_pos_train)
    spw_train = n_neg_train / n_pos_train
    model_b2 = XGBClassifier(
        tree_method="hist", n_jobs=-1, random_state=42,
        n_estimators=200, max_depth=6, learning_rate=0.1,
        scale_pos_weight=spw_train, eval_metric="aucpr",
    )
    model_b2.fit(X_train_raw, y_train)
    y_score_b2 = model_b2.predict_proba(X_test_raw)[:, 1].astype(np.float32)
    y_pred_b2 = (y_score_b2 >= 0.5).astype(np.int8)
    metrics_b2 = compute_metrics(y_test, y_pred_b2, y_score_b2)
    metrics_b2["cv_mean_pr_auc"] = round(float(np.mean(cv_b2_prauc)), 6)
    metrics_b2["cv_mean_f1"] = round(float(np.mean(cv_b2_f1)), 6)
    metrics_b2["scale_pos_weight"] = round(float(spw_train), 2)
    del model_b2, X_train_raw, X_test_raw
    gc.collect()

    print(f"      Test B1 (SMOTE)           | PR-AUC={metrics_b1['pr_auc']:.4f} | Recall={metrics_b1['recall']:.4f} | Prec={metrics_b1['precision']:.4f} | F1={metrics_b1['f1_score']:.4f}")
    print(f"      Test B2 (scale_pos_weight)| PR-AUC={metrics_b2['pr_auc']:.4f} | Recall={metrics_b2['recall']:.4f} | Prec={metrics_b2['precision']:.4f} | F1={metrics_b2['f1_score']:.4f}")

    # Pilih strategi terbaik berdasarkan PR-AUC & F1-Score
    score_b1 = metrics_b1["pr_auc"] + metrics_b1["f1_score"]
    score_b2 = metrics_b2["pr_auc"] + metrics_b2["f1_score"]
    best_strategy = "scale_pos_weight" if score_b2 >= score_b1 else "smote"
    print(f"      Strategi imbalance terbaik untuk Eksperimen C: {best_strategy}")

    # --- Eksperimen C: XGBoost + Fitur Rekayasa ---
    print("\n[3/5] Menjalankan Eksperimen C (XGBoost + Fitur Rekayasa Matematika Keuangan)...")
    X_train_eng = X_train_full[engineered_features].to_numpy(dtype=np.float32)
    X_test_eng = X_test_full[engineered_features].to_numpy(dtype=np.float32)

    if best_strategy == "scale_pos_weight":
        model_c = XGBClassifier(
            tree_method="hist", n_jobs=-1, random_state=42,
            n_estimators=250, max_depth=6, learning_rate=0.1,
            scale_pos_weight=spw_train, eval_metric="aucpr",
        )
        model_c.fit(X_train_eng, y_train)
    else:
        smote_c = SMOTE(sampling_strategy=0.1, random_state=42)
        X_tr_c_sm, y_tr_c_sm = smote_c.fit_resample(X_train_eng, y_train)
        model_c = XGBClassifier(
            tree_method="hist", n_jobs=-1, random_state=42,
            n_estimators=250, max_depth=6, learning_rate=0.1, eval_metric="aucpr",
        )
        model_c.fit(X_tr_c_sm, y_tr_c_sm)
        del X_tr_c_sm, y_tr_c_sm
        gc.collect()

    y_score_c = model_c.predict_proba(X_test_eng)[:, 1].astype(np.float32)
    y_pred_c = (y_score_c >= 0.5).astype(np.int8)
    metrics_c = compute_metrics(y_test, y_pred_c, y_score_c)
    metrics_c["imbalance_strategy"] = best_strategy
    joblib.dump(model_c, MODELS_DIR / "xgb_fraud_engineered.joblib")
    print(f"      Exp C | PR-AUC={metrics_c['pr_auc']:.4f} | Recall={metrics_c['recall']:.4f} | Prec={metrics_c['precision']:.4f} | F1={metrics_c['f1_score']:.4f} | FPR={metrics_c['fpr']:.6f}")

    # --- Eksperimen D: Autoencoder (200k sampel normal) ---
    print("\n[4/5] Menjalankan Eksperimen D (Autoencoder Tak Terawasi pada 200k sampel normal)...")
    normal_idx = np.flatnonzero(y_train == 0)
    rng = np.random.default_rng(42)
    sample_normal_idx = rng.choice(normal_idx, size=min(200_000, len(normal_idx)), replace=False)
    X_normal_sample = X_train_eng[sample_normal_idx]

    scaler_ae = StandardScaler()
    X_normal_scaled = scaler_ae.fit_transform(X_normal_sample).astype(np.float32)
    del X_normal_sample
    gc.collect()

    predict_mse_fn, ae_threshold, ae_backend = build_and_train_autoencoder(
        X_normal_scaled, batch_size=1024, epochs=15, seed=42
    )
    del X_normal_scaled
    gc.collect()

    X_test_scaled = scaler_ae.transform(X_test_eng).astype(np.float32)
    y_score_d = predict_mse_fn(X_test_scaled)
    y_pred_d = (y_score_d >= ae_threshold).astype(np.int8)
    metrics_d = compute_metrics(y_test, y_pred_d, y_score_d)
    metrics_d["anomaly_threshold_p99"] = round(float(ae_threshold), 6)
    metrics_d["backend"] = ae_backend
    print(f"      Exp D ({ae_backend}) | PR-AUC={metrics_d['pr_auc']:.4f} | Recall={metrics_d['recall']:.4f} | Prec={metrics_d['precision']:.4f} | F1={metrics_d['f1_score']:.4f}")

    del X_train_eng, X_test_eng, X_test_scaled, X_train_full, X_test_full
    gc.collect()

    # Simpan test scores untuk Fase 3 (kurva PR & confusion matrices)
    joblib.dump(
        {
            "y_test": y_test,
            "y_score_a": y_score_a,
            "y_pred_a": y_pred_a,
            "y_score_b1": y_score_b1,
            "y_pred_b1": y_pred_b1,
            "y_score_b2": y_score_b2,
            "y_pred_b2": y_pred_b2,
            "best_b_strategy": best_strategy,
            "y_score_c": y_score_c,
            "y_pred_c": y_pred_c,
            "y_score_d": y_score_d,
            "y_pred_d": y_pred_d,
        },
        MODELS_DIR / "test_scores.joblib",
        compress=3,
    )

    # --- Uji Eksternal: Credit Card Fraud ULB ---
    print("\n[5/5] Menjalankan Uji Generalisasi Eksternal pada dataset ULB Credit Card Fraud...")
    ulb_df = pd.read_csv(ULB_PATH)
    X_ulb = ulb_df.drop(columns=["Class"]).to_numpy(dtype=np.float32)
    y_ulb = ulb_df["Class"].to_numpy(dtype=np.int8)

    X_ulb_tr, X_ulb_te, y_ulb_tr, y_ulb_te = train_test_split(
        X_ulb, y_ulb, test_size=0.2, stratify=y_ulb, random_state=42
    )
    spw_ulb = float((len(y_ulb_tr) - y_ulb_tr.sum()) / max(1, y_ulb_tr.sum()))
    xgb_ulb = XGBClassifier(
        tree_method="hist", n_jobs=-1, random_state=42,
        n_estimators=200, max_depth=6, learning_rate=0.1,
        scale_pos_weight=spw_ulb, eval_metric="aucpr",
    )
    xgb_ulb.fit(X_ulb_tr, y_ulb_tr)
    ulb_score_xgb = xgb_ulb.predict_proba(X_ulb_te)[:, 1].astype(np.float32)
    ulb_pred_xgb = (ulb_score_xgb >= 0.5).astype(np.int8)
    metrics_ulb_xgb = compute_metrics(y_ulb_te, ulb_pred_xgb, ulb_score_xgb)

    # Autoencoder pada ULB
    scaler_ulb = StandardScaler()
    X_ulb_tr_norm = scaler_ulb.fit_transform(X_ulb_tr[y_ulb_tr == 0]).astype(np.float32)
    X_ulb_te_scaled = scaler_ulb.transform(X_ulb_te).astype(np.float32)
    predict_ulb_ae, ulb_ae_thresh, ulb_ae_backend = build_and_train_autoencoder(
        X_ulb_tr_norm, batch_size=256, epochs=15, seed=42
    )
    ulb_score_ae = predict_ulb_ae(X_ulb_te_scaled)
    ulb_pred_ae = (ulb_score_ae >= ulb_ae_thresh).astype(np.int8)
    metrics_ulb_ae = compute_metrics(y_ulb_te, ulb_pred_ae, ulb_score_ae)
    metrics_ulb_ae["anomaly_threshold_p99"] = round(float(ulb_ae_thresh), 6)
    metrics_ulb_ae["backend"] = ulb_ae_backend

    print(f"      ULB XGBoost     | PR-AUC={metrics_ulb_xgb['pr_auc']:.4f} | Recall={metrics_ulb_xgb['recall']:.4f} | Prec={metrics_ulb_xgb['precision']:.4f} | F1={metrics_ulb_xgb['f1_score']:.4f}")
    print(f"      ULB Autoencoder | PR-AUC={metrics_ulb_ae['pr_auc']:.4f} | Recall={metrics_ulb_ae['recall']:.4f} | Prec={metrics_ulb_ae['precision']:.4f} | F1={metrics_ulb_ae['f1_score']:.4f}")

    # Simpan ke outputs/results_summary.json
    summary = {}
    if OUTPUT_JSON.exists():
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            summary = json.load(f)

    summary["experiments_paysim"] = {
        "exp_a_rule_based": metrics_a,
        "exp_b1_xgb_raw_smote": metrics_b1,
        "exp_b2_xgb_raw_spw": metrics_b2,
        "best_b_strategy": best_strategy,
        "exp_c_xgb_engineered": metrics_c,
        "exp_d_autoencoder": metrics_d,
    }
    summary["external_validation_ulb"] = {
        "train_rows": int(len(y_ulb_tr)),
        "test_rows": int(len(y_ulb_te)),
        "test_fraud_count": int(y_ulb_te.sum()),
        "xgb_scale_pos_weight": metrics_ulb_xgb,
        "autoencoder": metrics_ulb_ae,
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    print(f"\nSelesai 03_train_experiments.py dalam {elapsed:.2f} detik.")


if __name__ == "__main__":
    main()
