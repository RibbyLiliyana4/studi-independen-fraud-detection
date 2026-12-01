"""Dashboard Streamlit untuk monitoring transaksi dan uji manual deteksi fraud."""

import json
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from api.main import TransactionRequest, compute_features_and_predict

API_BASE_URL = "http://127.0.0.1:8000"
SAMPLE_STREAM_PATH = ROOT_DIR / "models" / "sample_stream.csv"
SUMMARY_JSON_PATH = ROOT_DIR / "outputs" / "results_summary.json"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
)


def check_api_health() -> tuple[bool, dict]:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        if resp.status_code == 200:
            return True, resp.json()
    except Exception:
        pass
    return False, {}


def call_predict(payload: dict, use_api: bool) -> dict:
    if use_api:
        try:
            resp = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=3.0)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
    # Pakai fungsi lokal langsung kalau server FastAPI belum dinyalakan
    req = TransactionRequest(**payload)
    return compute_features_and_predict(req).model_dump()


@st.cache_data
def load_stream_data() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_STREAM_PATH)


@st.cache_data
def load_results_summary() -> dict:
    with open(SUMMARY_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    st.title("Fraud Detection Dashboard")

    with st.sidebar:
        st.header("Status API")
        if st.button("Cek Koneksi"):
            st.session_state["api_checked"] = True
        api_online, health_info = check_api_health()
        if api_online:
            st.success(f"FastAPI aktif di `{API_BASE_URL}`")
            st.json(health_info)
        else:
            st.warning("FastAPI offline, memakai fallback lokal.")

        st.divider()
        st.markdown("**Asumsi Biaya:**")
        st.markdown("- 1 unit PaySim = Rp 1")
        st.markdown("- Baseline: `LGD = 0.8`, `C_FP = Rp 50.000`")

    tab1, tab2 = st.tabs([
        "Simulasi Transaksi Real-Time",
        "Uji Manual & Ringkasan Eksperimen",
    ])

    # --- Tab 1: Simulasi Aliran Transaksi ---
    with tab1:
        stream_df = load_stream_data()
        if "stream_idx" not in st.session_state:
            st.session_state["stream_idx"] = 25
        if "stream_history" not in st.session_state:
            st.session_state["stream_history"] = []

        col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns([1.2, 1.2, 1.2, 2.4])
        with col_ctrl1:
            batch_step = st.number_input("Transaksi per batch", min_value=5, max_value=50, value=15, step=5)
        with col_ctrl2:
            if st.button("Proses Batch Berikutnya", type="primary"):
                st.session_state["stream_idx"] = min(len(stream_df), st.session_state["stream_idx"] + int(batch_step))
        with col_ctrl3:
            if st.button("Reset"):
                st.session_state["stream_idx"] = 15
                st.session_state["stream_history"] = []
        with col_ctrl4:
            n_show = st.slider("Jumlah transaksi dipantau", min_value=10, max_value=len(stream_df), value=st.session_state["stream_idx"])
            st.session_state["stream_idx"] = n_show

        subset = stream_df.iloc[: st.session_state["stream_idx"]].copy()
        records = []
        for idx, row in subset.iterrows():
            payload = {
                "step": int(row["step"]),
                "type": str(row["type"]),
                "amount": float(row["amount"]),
                "oldbalanceOrg": float(row["oldbalanceOrg"]),
                "newbalanceOrig": float(row["newbalanceOrig"]),
                "oldbalanceDest": float(row["oldbalanceDest"]),
                "newbalanceDest": float(row["newbalanceDest"]),
                "nameOrig": str(row["nameOrig"]),
                "nameDest": str(row["nameDest"]),
                "dest_velocity_count_24h": int(row.get("dest_velocity_count_24h", 0)),
                "dest_velocity_amount_24h": float(row.get("dest_velocity_amount_24h", 0.0)),
            }
            res = call_predict(payload, use_api=api_online)
            pdp = res["privacy_uupdp"]
            records.append({
                "idx": int(idx),
                "Step": int(row["step"]),
                "Tipe": str(row["type"]),
                "Nominal (Rp)": f"Rp {float(row['amount']):,.0f}",
                "Pengirim": f"{pdp['orig_masked_name']} ({pdp['orig_masked_account']})",
                "Penerima": f"{pdp['dest_masked_name']} ({pdp['dest_masked_account']})",
                "Prob Fraud": round(res["fraud_probability"], 4),
                "Status": "🚨 FRAUD" if res["is_fraud"] else "✅ Sah",
                "Risiko": res["risk_level"],
                "Loss Saved (Rp)": res["expected_loss_prevented_rp"],
                "_full_res": res,
            })

        res_df = pd.DataFrame(records)
        total_tx = len(res_df)
        fraud_detected = int((res_df["Status"] == "🚨 FRAUD").sum())
        alert_rate = (fraud_detected / total_tx * 100.0) if total_tx > 0 else 0.0
        total_loss_saved = float(res_df["Loss Saved (Rp)"].sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Transaksi Dipantau", f"{total_tx:,}")
        k2.metric("Fraud Terdeteksi", f"{fraud_detected:,}")
        k3.metric("Alert Rate", f"{alert_rate:.2f}%")
        k4.metric("Total Potential Loss Saved", f"Rp {total_loss_saved:,.0f}")

        display_cols = ["idx", "Step", "Tipe", "Nominal (Rp)", "Pengirim", "Penerima", "Prob Fraud", "Status", "Risiko"]
        st.subheader("Log Transaksi (Identitas Tersensor)")
        st.dataframe(res_df[display_cols].iloc[::-1], use_container_width=True, height=320)

        st.subheader("Detail Transaksi & Atribusi SHAP")
        fraud_indices = res_df.loc[res_df["Status"] == "🚨 FRAUD", "idx"].tolist()
        default_sel = fraud_indices[-1] if fraud_indices else res_df["idx"].iloc[-1]
        selected_idx = st.selectbox(
            "Pilih ID Transaksi (`idx`):",
            options=res_df["idx"].tolist()[::-1],
            index=res_df["idx"].tolist()[::-1].index(default_sel),
        )
        sel_record = res_df.loc[res_df["idx"] == selected_idx].iloc[0]["_full_res"]

        if sel_record["is_fraud"]:
            st.error(sel_record["analyst_summary_id"])
        else:
            st.info(sel_record["analyst_summary_id"])

        shap_df = pd.DataFrame(sel_record["top_5_shap_attributions"])
        c_left, c_right = st.columns([1.1, 1.3])
        with c_left:
            st.markdown("**Top-5 Kontribusi Fitur SHAP (Log-Odds)**")
            chart_df = shap_df.set_index("feature")[["shap_value"]]
            st.bar_chart(chart_df)
        with c_right:
            st.markdown("**Keterangan Fitur**")
            for item in sel_record["top_5_shap_attributions"]:
                st.markdown(f"- **{item['feature']}** ({item['direction']}): {item['explanation_id']}")

    # --- Tab 2: Uji Manual & Ringkasan ---
    with tab2:
        st.subheader("Uji Manual Transaksi")
        with st.form("manual_tx_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                m_step = st.number_input("Step (Jam)", min_value=1, value=400)
                m_type = st.selectbox("Tipe Transaksi", ["TRANSFER", "CASH_OUT"])
                m_amount = st.number_input("Nominal (Rp)", min_value=0.0, value=1500000.0, step=50000.0)
                m_orig_name = st.text_input("Nama Pengirim", value="Budi Santoso")
            with c2:
                m_old_orig = st.number_input("Saldo Awal Pengirim", min_value=0.0, value=1500000.0, step=50000.0)
                m_new_orig = st.number_input("Saldo Akhir Pengirim", min_value=0.0, value=0.0, step=50000.0)
                m_orig_acc = st.text_input("No. Rekening Pengirim", value="123456789012")
            with c3:
                m_old_dest = st.number_input("Saldo Awal Penerima", min_value=0.0, value=0.0, step=50000.0)
                m_new_dest = st.number_input("Saldo Akhir Penerima", min_value=0.0, value=0.0, step=50000.0)
                m_dest_name = st.text_input("Nama Penerima", value="Siti Rahayu")
                m_dest_acc = st.text_input("No. Rekening Penerima", value="987654321098")

            submitted = st.form_submit_button("Analisis Transaksi", type="primary")

        if submitted:
            manual_payload = {
                "step": int(m_step),
                "type": m_type,
                "amount": float(m_amount),
                "oldbalanceOrg": float(m_old_orig),
                "newbalanceOrig": float(m_new_orig),
                "oldbalanceDest": float(m_old_dest),
                "newbalanceDest": float(m_new_dest),
                "nameOrig": "C_MANUAL_ORIG",
                "nameDest": "C_MANUAL_DEST",
                "orig_name": m_orig_name,
                "orig_account": m_orig_acc,
                "dest_name": m_dest_name,
                "dest_account": m_dest_acc,
            }
            out = call_predict(manual_payload, use_api=api_online)
            if out["is_fraud"]:
                st.error(out["analyst_summary_id"])
            else:
                st.success(out["analyst_summary_id"])

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.markdown("**Data Tersensor (UU PDP)**")
                st.json(out["privacy_uupdp"])
            with col_m2:
                st.markdown("**Top-5 Atribusi SHAP**")
                st.dataframe(pd.DataFrame(out["top_5_shap_attributions"])[["feature", "feature_value", "shap_value", "direction"]])

        st.divider()
        st.subheader("Perbandingan Eksperimen A-D & Analisis Biaya")
        summary = load_results_summary()
        exp_pay = summary["experiments_paysim"]
        comp_rows = []
        for label, key in [
            ("Exp A (Rule-Based)", "exp_a_rule_based"),
            ("Exp B1 (XGB Raw + SMOTE)", "exp_b1_xgb_raw_smote"),
            ("Exp B2 (XGB Raw + SPW)", "exp_b2_xgb_raw_spw"),
            ("Exp C (XGB Engineered)", "exp_c_xgb_engineered"),
            ("Exp D (Autoencoder)", "exp_d_autoencoder"),
        ]:
            m = exp_pay[key]
            comp_rows.append({
                "Model": label,
                "PR-AUC": m["pr_auc"],
                "Recall": m["recall"],
                "Precision": m["precision"],
                "F1-Score": m["f1_score"],
                "FPR": m["fpr"],
                "Accuracy": m["accuracy"],
                "TP": m["tp"],
                "FP": m["fp"],
                "FN": m["fn"],
            })
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

        cost_info = summary.get("cost_analysis", {})
        if cost_info:
            st.markdown("**Dampak Ekonomi (Baseline: LGD=0.8, C_FP=Rp 50.000)**")
            c_a, c_b, c_c = st.columns(3)
            c_a.metric("Threshold Optimal", cost_info["optimal_threshold_baseline"]["threshold"])
            c_b.metric("Net Loss Saved (Exp C)", f"Rp {cost_info['optimal_threshold_baseline']['net_loss_saved_rp']:,.0f}")
            c_c.metric("Net Loss Saved (Rule-Based)", f"Rp {cost_info['rule_based_exp_a_baseline']['net_loss_saved_rp']:,.0f}")
            st.dataframe(pd.DataFrame(cost_info["sensitivity_scenarios"]), use_container_width=True)

        fig_col1, fig_col2 = st.columns(2)
        with fig_col1:
            if (FIGURES_DIR / "03_pr_curves_comparison.png").exists():
                st.image(str(FIGURES_DIR / "03_pr_curves_comparison.png"), caption="Kurva Precision-Recall")
        with fig_col2:
            if (FIGURES_DIR / "05_cost_sensitivity_curve.png").exists():
                st.image(str(FIGURES_DIR / "05_cost_sensitivity_curve.png"), caption="Kurva Sensitivitas Biaya")


if __name__ == "__main__":
    main()
