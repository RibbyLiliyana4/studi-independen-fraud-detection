"""FastAPI REST API untuk deteksi fraud, atribusi TreeSHAP, dan masking PII (UU PDP No. 27/2022)."""

import json
import math
import sys
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.privacy_utils import apply_uupdp_privacy

MODELS_DIR = ROOT_DIR / "models"
CONFIG_PATH = MODELS_DIR / "config.json"
MODEL_PATH = MODELS_DIR / "xgb_fraud_engineered.joblib"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

MODEL = joblib.load(MODEL_PATH)
BOOSTER = MODEL.get_booster()
FEATURES: List[str] = CONFIG["engineered_features"]
BENFORD_LOOKUP: List[float] = CONFIG["benford_dev_lookup"]
OPTIMAL_THRESHOLD: float = float(CONFIG["optimal_threshold"])

FEATURE_EXPLANATIONS_ID = {
    "errorBalanceOrig": "Selisih rekonsiliasi saldo pengirim (indikasi anomali pencatatan debit)",
    "errorBalanceDest": "Selisih rekonsiliasi saldo penerima (dana masuk tidak tercatat normal)",
    "drain_ratio_orig": "Rasio pengurasan saldo pengirim terhadap saldo awal",
    "is_orig_drained": "Indikator saldo pengirim terkuras habis menjadi nol",
    "amount": "Nominal transaksi",
    "oldbalanceOrg": "Saldo awal rekening pengirim",
    "newbalanceOrig": "Saldo akhir rekening pengirim",
    "oldbalanceDest": "Saldo awal rekening penerima",
    "newbalanceDest": "Saldo akhir rekening penerima",
    "type_encoded": "Tipe transaksi berisiko tinggi (TRANSFER vs CASH_OUT)",
    "dest_velocity_count_24h": "Frekuensi transaksi masuk ke rekening tujuan dalam 24 jam",
    "dest_velocity_amount_24h": "Akumulasi nominal masuk ke rekening tujuan dalam 24 jam",
    "first_digit": "Digit pertama nominal transaksi (uji Hukum Benford)",
    "benford_deviation": "Deviasi digit pertama terhadap distribusi Hukum Benford",
    "step": "Urutan waktu transaksi (jam ke-step)",
}

app = FastAPI(
    title="Fraud Detection API",
    description="REST API deteksi fraud (XGBoost, TreeSHAP, dan masking PII UU PDP No. 27/2022).",
    version="1.0.0",
)


class TransactionRequest(BaseModel):
    step: int = Field(..., ge=1, description="Langkah waktu (1 step = 1 jam)")
    type: str = Field(..., description="Tipe transaksi: TRANSFER atau CASH_OUT")
    amount: float = Field(..., ge=0, description="Nominal transaksi (Rp)")
    oldbalanceOrg: float = Field(..., ge=0, description="Saldo awal pengirim")
    newbalanceOrig: float = Field(..., ge=0, description="Saldo akhir pengirim")
    oldbalanceDest: float = Field(..., ge=0, description="Saldo awal penerima")
    newbalanceDest: float = Field(..., ge=0, description="Saldo akhir penerima")
    nameOrig: str = Field(default="C1000000001", description="ID akun pengirim")
    nameDest: str = Field(default="C2000000002", description="ID akun penerima")
    dest_velocity_count_24h: int = Field(default=0, ge=0, description="Jumlah transaksi ke tujuan dalam 24 jam terakhir")
    dest_velocity_amount_24h: float = Field(default=0.0, ge=0.0, description="Total nominal ke tujuan dalam 24 jam terakhir")
    orig_name: Optional[str] = Field(default=None, description="Nama nasabah pengirim (opsional)")
    orig_account: Optional[str] = Field(default=None, description="Nomor rekening pengirim (opsional)")
    dest_name: Optional[str] = Field(default=None, description="Nama nasabah penerima (opsional)")
    dest_account: Optional[str] = Field(default=None, description="Nomor rekening penerima (opsional)")


class ShapAttribution(BaseModel):
    feature: str
    feature_value: float
    shap_value: float
    direction: str
    explanation_id: str


class PredictResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    optimal_threshold: float
    risk_level: str
    expected_loss_prevented_rp: float
    privacy_uupdp: dict
    engineered_features_values: dict
    top_5_shap_attributions: List[ShapAttribution]
    analyst_summary_id: str


def _first_digit(amount: float) -> int:
    if amount <= 0:
        return 0
    exp = math.floor(math.log10(amount))
    d = math.floor(amount / (10.0 ** exp))
    return int(max(1, min(9, d)))


def compute_features_and_predict(tx: TransactionRequest) -> PredictResponse:
    tx_type = tx.type.strip().upper()
    if tx_type not in ("TRANSFER", "CASH_OUT"):
        raise HTTPException(status_code=400, detail="Tipe transaksi harus TRANSFER atau CASH_OUT.")

    type_encoded = 1 if tx_type == "TRANSFER" else 0
    err_orig = tx.newbalanceOrig + tx.amount - tx.oldbalanceOrg
    err_dest = tx.oldbalanceDest + tx.amount - tx.newbalanceDest
    drain_ratio = tx.amount / (tx.oldbalanceOrg + 1e-6)
    is_drained = 1 if tx.newbalanceOrig == 0 else 0
    fd = _first_digit(tx.amount)
    benford_dev = float(BENFORD_LOOKUP[fd]) if 0 <= fd < len(BENFORD_LOOKUP) else 0.0

    feat_dict = {
        "step": float(tx.step),
        "type_encoded": float(type_encoded),
        "amount": float(tx.amount),
        "oldbalanceOrg": float(tx.oldbalanceOrg),
        "newbalanceOrig": float(tx.newbalanceOrig),
        "oldbalanceDest": float(tx.oldbalanceDest),
        "newbalanceDest": float(tx.newbalanceDest),
        "errorBalanceOrig": float(err_orig),
        "errorBalanceDest": float(err_dest),
        "drain_ratio_orig": float(drain_ratio),
        "is_orig_drained": float(is_drained),
        "dest_velocity_count_24h": float(tx.dest_velocity_count_24h),
        "dest_velocity_amount_24h": float(tx.dest_velocity_amount_24h),
        "first_digit": float(fd),
        "benford_deviation": float(benford_dev),
    }

    x_arr = np.array([[feat_dict[col] for col in FEATURES]], dtype=np.float32)
    prob = float(MODEL.predict_proba(x_arr)[0, 1])
    is_fraud = prob >= OPTIMAL_THRESHOLD

    if prob >= 0.80:
        risk_level = "KRITIS"
    elif prob >= OPTIMAL_THRESHOLD:
        risk_level = "TINGGI"
    elif prob >= 0.01:
        risk_level = "SEDANG"
    else:
        risk_level = "RENDAH"

    # TreeSHAP exact via XGBoost native pred_contribs
    contribs = BOOSTER.predict(xgb.DMatrix(x_arr, feature_names=FEATURES), pred_contribs=True)[0, :-1]
    top_idx = np.argsort(np.abs(contribs))[::-1][:5]

    top_5 = []
    for i in top_idx:
        fname = FEATURES[i]
        sv = float(contribs[i])
        fval = float(feat_dict[fname])
        direction = "Mendorong Fraud (+)" if sv >= 0 else "Menurunkan Risiko (-)"
        desc = FEATURE_EXPLANATIONS_ID.get(fname, fname)
        top_5.append(
            ShapAttribution(
                feature=fname,
                feature_value=round(fval, 4),
                shap_value=round(sv, 6),
                direction=direction,
                explanation_id=f"{desc} (nilai={fval:,.2f}, kontribusi SHAP={sv:+.4f})",
            )
        )

    orig_pdp = apply_uupdp_privacy(tx.nameOrig, full_name=tx.orig_name, account_number=tx.orig_account)
    dest_pdp = apply_uupdp_privacy(tx.nameDest, full_name=tx.dest_name, account_number=tx.dest_account)

    privacy_out = {
        "orig_masked_name": orig_pdp["masked_name"],
        "orig_masked_account": orig_pdp["masked_account"],
        "orig_pseudonym_sha256": orig_pdp["pseudonym_hash"],
        "dest_masked_name": dest_pdp["masked_name"],
        "dest_masked_account": dest_pdp["masked_account"],
        "dest_pseudonym_sha256": dest_pdp["pseudonym_hash"],
    }

    lgd = float(CONFIG.get("baseline_lgd", 0.8))
    loss_prevented = round(lgd * tx.amount, 2) if is_fraud else 0.0

    top_reason = top_5[0].explanation_id if top_5 else "-"
    if is_fraud:
        summary_id = (
            f"PERINGATAN FRAUD ({risk_level}): Transaksi {tx_type} sebesar Rp {tx.amount:,.0f} "
            f"dari {orig_pdp['masked_name']} ({orig_pdp['masked_account']}) ke {dest_pdp['masked_name']} "
            f"({dest_pdp['masked_account']}) memiliki probabilitas fraud {prob*100:.2f}% "
            f"(>= threshold {OPTIMAL_THRESHOLD:.2f}). Pemicu utama: {top_reason}."
        )
    else:
        summary_id = (
            f"TRANSAKSI SAH ({risk_level}): Transaksi {tx_type} sebesar Rp {tx.amount:,.0f} "
            f"dari {orig_pdp['masked_name']} ke {dest_pdp['masked_name']} memiliki probabilitas fraud "
            f"{prob*100:.4f}% (< threshold {OPTIMAL_THRESHOLD:.2f}). Faktor dominan: {top_reason}."
        )

    return PredictResponse(
        is_fraud=is_fraud,
        fraud_probability=round(prob, 6),
        optimal_threshold=OPTIMAL_THRESHOLD,
        risk_level=risk_level,
        expected_loss_prevented_rp=loss_prevented,
        privacy_uupdp=privacy_out,
        engineered_features_values={k: round(v, 4) for k, v in feat_dict.items()},
        top_5_shap_attributions=top_5,
        analyst_summary_id=summary_id,
    )


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model": "xgb_fraud_engineered",
        "optimal_threshold": OPTIMAL_THRESHOLD,
        "features_count": len(FEATURES),
    }


@app.post("/predict", response_model=PredictResponse)
async def predict_transaction(tx: TransactionRequest):
    return compute_features_and_predict(tx)
