import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.aws_client import (
    check_aws_connection,
    generate_bedrock_diagnosis,
    log_scan_to_dynamodb,
    upload_csv_to_s3,
)
from core.drift_engine import analyze_drift
from core.self_healer import heal_dataset

st.set_page_config(
    page_title="DriftGuard AI | Autonomous ML Data-Drift & Self-Healing",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B0F19;
        color: #E2E8F0;
    }
    .metric-card {
        background: linear-gradient(135deg, #131B2E 0%, #1A243D 100%);
        border: 1px solid #2A3958;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
    }
    .metric-title {
        font-size: 0.85rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        margin-top: 4px;
    }
    .ai-box {
        background-color: #111827;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 16px 20px;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []
if "healed_df" not in st.session_state:
    st.session_state.healed_df = None
if "heal_actions" not in st.session_state:
    st.session_state.heal_actions = []

with st.sidebar:
    st.markdown("## 🛡️ DriftGuard AI")
    st.caption("Autonomous ML Data-Drift & Self-Healing Platform")
    st.divider()

    aws_status = check_aws_connection()
    if aws_status["connected"]:
        st.success(f"AWS Connected ({aws_status['region']})")
    else:
        st.warning("AWS Cloud: Standby Mode (Ready for Keys)")

    st.markdown("### 1. Data Ingestion Mode")
    data_mode = st.radio(
        "Choose input source:",
        ["1-Click Demo Datasets (Sample Bug)", "Upload Custom CSV Files"],
        index=0,
    )

    baseline_df = None
    prod_df = None
    dataset_label = "prod_corrupted.csv"

    if data_mode == "1-Click Demo Datasets (Sample Bug)":
        if os.path.exists("sample_data/baseline_train.csv") and os.path.exists("sample_data/prod_corrupted.csv"):
            baseline_df = pd.read_csv("sample_data/baseline_train.csv")
            prod_df = pd.read_csv("sample_data/prod_corrupted.csv")
            st.info(
                "Loaded `baseline_train.csv` vs `prod_corrupted.csv` (1,000 rows)")
        else:
            st.error("Run `python generate_samples.py` first!")
    else:
        base_file = st.file_uploader(
            "Upload Baseline CSV (`train.csv`)", type=["csv"])
        prod_file = st.file_uploader(
            "Upload Production Batch CSV", type=["csv"])
        if base_file and prod_file:
            baseline_df = pd.read_csv(base_file)
            prod_df = pd.read_csv(prod_file)
            dataset_label = prod_file.name

    st.divider()
    st.markdown("**AWS Serverless Architecture**")
    st.caption(
        "• Storage: Amazon S3\n• Compute: AWS Lambda\n• GenAI: Amazon Bedrock\n• Logs: Amazon DynamoDB")

st.markdown("# 🛡️ DriftGuard AI — Production Data Reliability Console")
st.markdown("Detect silent ML data drift, diagnose upstream root causes with **Amazon Bedrock**, and self-heal corrupted batches in one click.")

if baseline_df is not None and prod_df is not None:
    if st.button("🚀 Run Drift Scan & AI Diagnosis", type="primary", use_container_width=True):
        with st.spinner("Uploading batch to S3, running KS-Test drift engine & querying Amazon Bedrock..."):
            s3_res = upload_csv_to_s3(prod_df.to_csv(
                index=False).encode("utf-8"), dataset_label)
            report = analyze_drift(baseline_df, prod_df)
            ai_res = generate_bedrock_diagnosis(report)
            ddb_res = log_scan_to_dynamodb(dataset_label, report)

            st.session_state.latest_report = report
            st.session_state.latest_ai = ai_res
            st.session_state.latest_s3 = s3_res
            st.session_state.latest_ddb = ddb_res
            st.session_state.healed_df = None
            st.session_state.heal_actions = []
            st.session_state.scan_history.insert(0, ddb_res["item"])

    if "latest_report" in st.session_state:
        report = st.session_state.latest_report
        ai_res = st.session_state.latest_ai
        s3_res = st.session_state.latest_s3
        ddb_res = st.session_state.latest_ddb

        st.caption(
            f"**Pipeline Trace:** Storage = `{s3_res['status']}` (`{s3_res['uri']}`)  |  Database = `{ddb_res['status']}` (`{ddb_res['item']['scan_id']}`)"
        )

        score = report["health_score"]
        score_color = "#22C55E" if score >= 80 else (
            "#F59E0B" if score >= 50 else "#EF4444")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Data Health Score</div>'
                f'<div class="metric-value" style="color:{score_color};">{score} / 100</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Pipeline Status</div>'
                f'<div class="metric-value" style="color:{score_color}; font-size:1.5rem; padding-top:6px;">{report["status"]}</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Drifted Features</div>'
                f'<div class="metric-value" style="color:#38BDF8;">{report["drifted_count"]} / {report["total_features"]}</div></div>',
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Avg Null Anomaly</div>'
                f'<div class="metric-value" style="color:#F472B6;">+{report["avg_null_spike"]}%</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        left_col, right_col = st.columns([1.1, 1.2])

        with left_col:
            st.subheader("🧠 GenAI Root-Cause Diagnosis")
            st.caption(f"Powered by **{ai_res['source']}**")
            st.markdown(
                f'<div class="ai-box">{ai_res["diagnosis"]}</div>', unsafe_allow_html=True)

            st.markdown("### 🩹 Autonomous Self-Healing")
            if st.button("✨ Auto-Heal Corrupted Batch Now", use_container_width=True):
                healed_df, actions = heal_dataset(baseline_df, prod_df)
                st.session_state.healed_df = healed_df
                st.session_state.heal_actions = actions

            if st.session_state.healed_df is not None:
                st.success("Dataset Repaired Successfully!")
                for act in st.session_state.heal_actions:
                    st.markdown(f"- {act}")

                post_heal_report = analyze_drift(
                    baseline_df, st.session_state.healed_df)
                st.info(
                    f"**Post-Heal Health Score:** `{report['health_score']}/100` → **`{post_heal_report['health_score']}/100 ({post_heal_report['status']})`**"
                )

                csv_buffer = st.session_state.healed_df.to_csv(
                    index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Repaired Production CSV",
                    data=csv_buffer,
                    file_name=f"healed_{dataset_label}",
                    mime="text/csv",
                    use_container_width=True,
                )

        with right_col:
            st.subheader("📊 Feature-Level Drift Breakdown")
            feat_df = pd.DataFrame(report["features"])
            st.dataframe(
                feat_df[["feature", "type", "drifted", "drift_score",
                         "base_summary", "prod_summary", "reason"]],
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("🔍 Distribution Inspector (Baseline vs. Production)")
            selected_feat = st.selectbox("Select feature to inspect:", [
                                         f["feature"] for f in report["features"]])

            if pd.api.types.is_numeric_dtype(baseline_df[selected_feat]):
                fig = go.Figure()
                fig.add_trace(
                    go.Histogram(
                        x=baseline_df[selected_feat].dropna(),
                        name="Baseline (Train)",
                        marker_color="#22C55E",
                        opacity=0.65,
                    )
                )
                fig.add_trace(
                    go.Histogram(
                        x=prod_df[selected_feat].dropna(),
                        name="Production Batch",
                        marker_color="#EF4444",
                        opacity=0.65,
                    )
                )
                fig.update_layout(
                    barmode="overlay",
                    template="plotly_dark",
                    paper_bgcolor="#0B0F19",
                    plot_bgcolor="#131B2E",
                    height=320,
                    margin=dict(l=20, r=20, t=30, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                b_counts = baseline_df[selected_feat].fillna(
                    "MISSING").value_counts(normalize=True).reset_index()
                b_counts.columns = [selected_feat, "Proportion"]
                b_counts["Dataset"] = "Baseline"

                p_counts = prod_df[selected_feat].fillna(
                    "MISSING").value_counts(normalize=True).reset_index()
                p_counts.columns = [selected_feat, "Proportion"]
                p_counts["Dataset"] = "Production"

                comb = pd.concat([b_counts, p_counts])
                fig = px.bar(
                    comb,
                    x=selected_feat,
                    y="Proportion",
                    color="Dataset",
                    barmode="group",
                    color_discrete_map={
                        "Baseline": "#22C55E", "Production": "#EF4444"},
                    template="plotly_dark",
                )
                fig.update_layout(
                    paper_bgcolor="#0B0F19",
                    plot_bgcolor="#131B2E",
                    height=320,
                    margin=dict(l=20, r=20, t=30, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)

        if st.session_state.scan_history:
            st.markdown("---")
            st.subheader("🗄️ Audit History (Amazon DynamoDB Log)")
            st.dataframe(pd.DataFrame(st.session_state.scan_history),
                         use_container_width=True, hide_index=True)
else:
    st.info("👈 Select **1-Click Demo Datasets** or upload your CSV files in the sidebar to begin.")
