import os
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.aws_client import (
    bootstrap_aws_resources,
    fetch_dynamodb_history,
    generate_bedrock_diagnosis,
    list_s3_objects,
    log_scan_to_dynamodb,
    upload_csv_to_s3,
)
from core.drift_engine import analyze_drift
from core.self_healer import heal_dataset

st.set_page_config(
    page_title="DriftGuard AI | 3D Winter ML Reliability & Self-Healing",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stApp {
        background-color: #040711;
        background-image:
            radial-gradient(circle at 18% 12%, rgba(56, 189, 248, 0.14) 0%, transparent 42%),
            radial-gradient(circle at 82% 28%, rgba(99, 102, 241, 0.14) 0%, transparent 45%),
            radial-gradient(circle at 50% 88%, rgba(14, 165, 233, 0.10) 0%, transparent 50%),
            linear-gradient(rgba(56, 189, 248, 0.035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(56, 189, 248, 0.035) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 100% 100%, 44px 44px, 44px 44px;
        background-attachment: fixed;
        color: #F8FAFC;
    }
    @keyframes spin3d {
        0% { transform: rotateX(-22deg) rotateY(0deg); }
        100% { transform: rotateX(-22deg) rotateY(360deg); }
    }
    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 25px rgba(56, 189, 248, 0.25); }
        50% { box-shadow: 0 0 45px rgba(56, 189, 248, 0.55); }
    }
    @keyframes float3d {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-4px); }
    }
    .portal-3d {
        background: radial-gradient(circle at 20% 50%, #172554 0%, #0F172A 55%, #070B14 100%);
        border: 1px solid #38BDF8;
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        animation: pulseGlow 4s infinite ease-in-out;
    }
    .scene-3d {
        width: 90px;
        height: 90px;
        perspective: 500px;
        flex-shrink: 0;
        margin-right: 16px;
    }
    .cube-3d {
        width: 100%;
        height: 100%;
        position: relative;
        transform-style: preserve-3d;
        animation: spin3d 9s infinite linear;
    }
    .face {
        position: absolute;
        width: 90px;
        height: 90px;
        border: 2px solid #38BDF8;
        background: rgba(56, 189, 248, 0.14);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 13px;
        color: #E0F2FE;
        box-shadow: inset 0 0 18px rgba(56, 189, 248, 0.35);
    }
    .front  { transform: rotateY(0deg) translateZ(45px); }
    .back   { transform: rotateY(180deg) translateZ(45px); }
    .right  { transform: rotateY(90deg) translateZ(45px); }
    .left   { transform: rotateY(-90deg) translateZ(45px); }
    .top    { transform: rotateX(90deg) translateZ(45px); }
    .bottom { transform: rotateX(-90deg) translateZ(45px); }

    .metric-card {
        background: linear-gradient(145deg, #111827 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-bottom: 4px solid #38BDF8;
        border-radius: 14px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .metric-card:hover {
        transform: perspective(800px) rotateX(6deg) translateY(-5px);
        box-shadow: 0 16px 32px rgba(56, 189, 248, 0.28);
        border-color: #38BDF8;
    }
    .metric-title {
        font-size: 0.78rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.09em;
    }
    .metric-value {
        font-size: 2.1rem;
        font-weight: 800;
        margin-top: 6px;
    }
    .pipeline-3d-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        background: linear-gradient(90deg, #0F172A, #1E293B, #0F172A);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 12px 18px;
        margin: 10px 0 18px 0;
        box-shadow: 0 8px 20px rgba(0,0,0,0.45);
    }
    .pipe-node {
        flex: 1;
        text-align: center;
        padding: 8px 10px;
        border-radius: 8px;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.45);
        font-size: 0.82rem;
        font-weight: 700;
        color: #E0F2FE;
        animation: float3d 3s infinite ease-in-out;
    }
    .ai-box {
        background: linear-gradient(145deg, #0F172A 0%, #172033 100%);
        border: 1px solid #1E3A5F;
        border-left: 4px solid #38BDF8;
        border-bottom: 3px solid #1E3A5F;
        border-radius: 12px;
        padding: 18px 20px;
        line-height: 1.65;
        font-size: 0.95rem;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.45);
    }
    .ai-box code {
        background-color: #1E293B;
        color: #38BDF8;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
    }
    .heal-3d-card {
        background: linear-gradient(135deg, #064E3B 0%, #0F172A 100%);
        border: 1px solid #22C55E;
        border-bottom: 4px solid #22C55E;
        border-radius: 12px;
        padding: 16px 20px;
        margin-top: 12px;
        box-shadow: 0 10px 25px rgba(34, 197, 94, 0.25);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_ai_html(text: str) -> str:
    html = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", text)
    html = re.sub(r"`(.*?)`", r"<code>\1</code>", html)
    return html.replace("\n\n", "<br><br>").replace("\n", "<br>")


if "healed_df" not in st.session_state:
    st.session_state.healed_df = None
if "heal_actions" not in st.session_state:
    st.session_state.heal_actions = []

aws_info = bootstrap_aws_resources()

with st.sidebar:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090E1C 0%, #050811 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.3);
            box-shadow: 6px 0 28px rgba(0, 0, 0, 0.65);
        }
        @keyframes shieldFloat3d {
            0%, 100% { transform: perspective(500px) rotateY(-10deg) translateY(0px); }
            50% { transform: perspective(500px) rotateY(10deg) translateY(-4px); }
        }
        .sidebar-logo-3d {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 12px 14px;
            border-radius: 14px;
            background: linear-gradient(145deg, #0F172A 0%, #1E293B 100%);
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-bottom: 3px solid #38BDF8;
            box-shadow: 0 10px 22px rgba(56, 189, 248, 0.18);
            margin-bottom: 12px;
        }
        .shield-svg-3d {
            animation: shieldFloat3d 4s infinite ease-in-out;
        }
        .aws-pod-3d {
            background: linear-gradient(135deg, #064E3B 0%, #0F172A 100%);
            border: 1px solid #22C55E;
            border-bottom: 3px solid #22C55E;
            border-radius: 12px;
            padding: 12px 14px;
            box-shadow: 0 8px 20px rgba(34, 197, 94, 0.22);
            margin-bottom: 14px;
        }
        .arch-card-3d {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            border: 1px solid #334155;
            border-left: 3px solid #38BDF8;
            border-bottom: 3px solid #1E3A5F;
            border-radius: 10px;
            padding: 8px 12px;
            margin-bottom: 8px;
            font-size: 0.84rem;
            color: #E2E8F0;
            box-shadow: 0 6px 14px rgba(0, 0, 0, 0.45);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .arch-card-3d:hover {
            transform: perspective(600px) rotateX(6deg) translateX(4px);
            border-color: #38BDF8;
        }
                [data-testid="stHeader"] {
            background: rgba(5, 8, 17, 0.75) !important;
            backdrop-filter: blur(10px);
        }
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapseButton"] button {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%) !important;
            border: 1px solid #38BDF8 !important;
            border-radius: 10px !important;
            color: #38BDF8 !important;
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.45) !important;
            opacity: 1 !important;
            visibility: visible !important;
        }
        [data-testid="collapsedControl"] svg,
        [data-testid="stSidebarCollapseButton"] svg {
            fill: #38BDF8 !important;
            color: #38BDF8 !important;
            width: 20px !important;
            height: 20px !important;
        }
        [data-testid="stSidebar"] > div:first-child {
            background: radial-gradient(circle at 15% 10%, #172554 0%, #090E1C 45%, #050811 100%) !important;
        }
                /* Force sidebar collapse/expand button to stay permanently visible without hover */
        [data-testid="stSidebarHeader"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"] {
            opacity: 1 !important;
            visibility: visible !important;
            display: flex !important;
        }
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="collapsedControl"] button {
            opacity: 1 !important;
            visibility: visible !important;
            transform: scale(1) !important;
        }
                [data-testid="stSidebar"] {
            min-width: 315px !important;
            max-width: 315px !important;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding: 1.2rem 1.25rem 2rem 1.25rem !important;
        }
        .sidebar-logo-3d {
            padding: 14px 16px !important;
            margin-bottom: 16px !important;
        }
        .aws-pod-3d {
            padding: 14px 16px !important;
            margin-bottom: 18px !important;
            line-height: 1.55 !important;
        }
        .arch-card-3d {
            padding: 10px 14px !important;
            margin-bottom: 10px !important;
            font-size: 0.88rem !important;
        }

        </style>

        <div class="sidebar-logo-3d">
            <svg class="shield-svg-3d" width="44" height="44" viewBox="0 0 64 64" fill="none" xmlns="http://w3.org">
                <defs>
                    <linearGradient id="shieldGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#38BDF8"/>
                        <stop offset="100%" stop-color="#818CF8"/>
                    </linearGradient>
                </defs>
                <path d="M32 4L10 14V30C10 45.5 19.4 58.6 32 62C44.6 58.6 54 45.5 54 30V14L32 4Z" fill="#090E1C" stroke="url(#shieldGrad)" stroke-width="4"/>
                <path d="M20 34L27 25L34 38L44 22" stroke="#38BDF8" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
                <circle cx="44" cy="22" r="3.5" fill="#22C55E"/>
            </svg>
            <div>
                <div style="font-size:1.3rem; font-weight:800; color:#F8FAFC; line-height:1.1;">DriftGuard AI</div>
                <div style="font-size:0.72rem; color:#38BDF8; letter-spacing:0.08em; font-weight:700;">3D WINTER ML SHIELD</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if aws_info["connected"]:
        st.markdown(
            f"""
            <div class="aws-pod-3d">
                <div style="font-weight:800; color:#4ADE80; font-size:0.9rem;">🟢 AWS Cloud Active</div>
                <div style="color:#CBD5E1; font-size:0.78rem; margin-top:4px;">
                    🪣 S3: <strong>{aws_info['bucket']}</strong><br>
                    🗄️ DB: <strong>{aws_info['table']}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("Standby Mode")

    st.markdown("### 1. Pipeline Data Source")
    data_mode = st.radio(
        "Select source:",
        ["❄️ Winter Holiday Surge (Demo)", "Upload Custom CSV Files"],
        index=0,
        key="pipeline_source_radio",
    )

    baseline_df = None
    prod_df = None
    dataset_label = "winter_holiday_batch.csv"

    if data_mode == "❄️ Winter Holiday Surge (Demo)":
        if os.path.exists("sample_data/baseline_train.csv") and os.path.exists(
            "sample_data/prod_corrupted.csv"
        ):
            baseline_df = pd.read_csv("sample_data/baseline_train.csv")
            prod_df = pd.read_csv("sample_data/prod_corrupted.csv")
            st.caption("✅ Winter ETA Dataset Ready (1,000 rows)")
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
    st.markdown("### 2. 3D AWS Stack")
    st.markdown(
        """
        <div class="arch-card-3d">🪣 <strong>Amazon S3</strong> • Batch Storage</div>
        <div class="arch-card-3d">⚡ <strong>AWS Lambda</strong> • Event Trigger</div>
        <div class="arch-card-3d">🧠 <strong>Amazon Bedrock</strong> • GenAI Root Cause</div>
        <div class="arch-card-3d">🗄️ <strong>Amazon DynamoDB</strong> • Audit Vault</div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="portal-3d">
        <div>
            <div style="display:inline-block; padding:3px 12px; border-radius:999px; background:rgba(56,189,248,0.18); border:1px solid #38BDF8; color:#38BDF8; font-size:0.75rem; font-weight:700; letter-spacing:0.1em; margin-bottom:8px;">
                ❄️ AWS WINTER HACKS • AUTONOMOUS 3D ML SHIELD
            </div>
            <h1 style="margin:0; font-size:2rem; background:linear-gradient(90deg, #F8FAFC, #38BDF8, #A5B4FC); -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                DriftGuard AI — 3D Reliability Console
            </h1>
            <p style="margin:8px 0 0 0; color:#CBD5E1; font-size:0.95rem;">
                Real-time 3D statistical drift topology, GenAI root-cause diagnosis, and 1-click self-healing for winter logistics pipelines.
            </p>
        </div>
        <div class="scene-3d">
            <div class="cube-3d">
                <div class="face front">AWS S3</div>
                <div class="face back">3D DRIFT</div>
                <div class="face right">BEDROCK</div>
                <div class="face left">LAMBDA</div>
                <div class="face top">DYNAMO</div>
                <div class="face bottom">HEAL AI</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if baseline_df is not None and prod_df is not None:
    if st.button(
        "🚀 Run S3 Ingestion, 3D Drift Scan & AI Diagnosis",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner(
            "Ingesting batch to Amazon S3, computing 3D drift manifold & logging to DynamoDB..."
        ):
            s3_res = upload_csv_to_s3(
                prod_df.to_csv(index=False).encode("utf-8"), dataset_label
            )
            report = analyze_drift(baseline_df, prod_df)
            ai_res = generate_bedrock_diagnosis(report)
            ddb_res = log_scan_to_dynamodb(dataset_label, report)

            st.session_state.latest_report = report
            st.session_state.latest_ai = ai_res
            st.session_state.latest_s3 = s3_res
            st.session_state.latest_ddb = ddb_res
            st.session_state.healed_df = None
            st.session_state.heal_actions = []

    if "latest_report" in st.session_state:
        report = st.session_state.latest_report
        ai_res = st.session_state.latest_ai
        ddb_res = st.session_state.latest_ddb

        heal_state = (
            "4. S3 Healed Synced ✅"
            if st.session_state.healed_df is not None
            else "4. Ready for Auto-Heal 🩹"
        )
        st.markdown(
            f"""
            <div class="pipeline-3d-bar">
                <div class="pipe-node">1. Amazon S3 Ingested ✅</div>
                <div style="color:#38BDF8; font-weight:800;">➔</div>
                <div class="pipe-node">2. KS-Test & 3D Scan ✅</div>
                <div style="color:#38BDF8; font-weight:800;">➔</div>
                <div class="pipe-node">3. DynamoDB ({ddb_res['item']['scan_id']}) ✅</div>
                <div style="color:#38BDF8; font-weight:800;">➔</div>
                <div class="pipe-node">{heal_state}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        score = report["health_score"]
        score_color = (
            "#22C55E" if score >= 80 else (
                "#F59E0B" if score >= 50 else "#EF4444")
        )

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
                f'<div class="metric-value" style="color:{score_color}; font-size:1.45rem; padding-top:8px;">{report["status"]}</div></div>',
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

        left_col, right_col = st.columns([1.05, 1.25])

        with left_col:
            st.subheader("🧠 GenAI Root-Cause Diagnosis")
            st.caption(f"Engine: **{ai_res['source']}**")
            st.markdown(
                f'<div class="ai-box">{format_ai_html(ai_res["diagnosis"])}</div>',
                unsafe_allow_html=True,
            )

            st.markdown("### 🩹 Autonomous 3D Self-Healing")
            if st.button(
                "✨ Auto-Heal Corrupted Batch & Sync to S3", use_container_width=True
            ):
                healed_df, actions = heal_dataset(baseline_df, prod_df)
                healed_s3 = upload_csv_to_s3(
                    healed_df.to_csv(index=False).encode("utf-8"),
                    f"healed_{dataset_label}",
                    folder="healed-batches",
                )
                st.session_state.healed_df = healed_df
                st.session_state.heal_actions = actions
                st.session_state.healed_s3_uri = healed_s3["uri"]

            if st.session_state.healed_df is not None:
                post_heal_report = analyze_drift(
                    baseline_df, st.session_state.healed_df
                )
                st.markdown(
                    f"""
                    <div class="heal-3d-card">
                        <div style="font-weight:800; color:#4ADE80; font-size:1rem;">✅ Autonomous Self-Healing Complete • Synced to Amazon S3</div>
                        <div style="color:#E2E8F0; margin-top:4px; font-size:0.92rem;">
                            Health Score: <strong>{report['health_score']}/100</strong> ➔ <strong style="color:#38BDF8;">{post_heal_report['health_score']}/100 ({post_heal_report['status']})</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                for act in st.session_state.heal_actions:
                    st.markdown(f"- {act}")

                csv_buffer = st.session_state.healed_df.to_csv(index=False).encode(
                    "utf-8"
                )
                st.download_button(
                    label="⬇️ Download Repaired Production CSV",
                    data=csv_buffer,
                    file_name=f"healed_{dataset_label}",
                    mime="text/csv",
                    use_container_width=True,
                )

        with right_col:
            st.subheader("📊 Feature-Level Drift Breakdown")
            st.caption(
                "👆 Click any feature row below (or use the selector) to inspect live telemetry & charts."
            )
            feat_df = pd.DataFrame(report["features"])
            display_df = feat_df[
                [
                    "feature",
                    "type",
                    "drifted",
                    "drift_score",
                    "base_summary",
                    "prod_summary",
                    "reason",
                ]
            ].copy()
            display_df.columns = [
                "Feature",
                "Type",
                "Drifted",
                "Drift Score",
                "Baseline",
                "Production",
                "Diagnosis",
            ]

            table_event = st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
            )

            feature_names = [f["feature"] for f in report["features"]]
            selected_idx = 0
            if table_event and table_event.selection and table_event.selection.rows:
                selected_idx = table_event.selection.rows[0]

            selected_feat = st.selectbox(
                "🔍 Active Feature Inspector:",
                feature_names,
                index=selected_idx,
            )

            active_meta = next(
                f for f in report["features"] if f["feature"] == selected_feat
            )
            badge_color = "#EF4444" if active_meta["drifted"] else "#22C55E"
            badge_text = "DRIFT DETECTED" if active_meta["drifted"] else "HEALTHY"
            st.markdown(
                f"""
                <div style="background:#0F172A; border:1px solid {badge_color}; border-left:4px solid {badge_color}; border-radius:10px; padding:10px 14px; margin-bottom:10px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <strong style="color:#F8FAFC; font-size:0.95rem;">{selected_feat} ({active_meta['type']})</strong>
                        <span style="color:{badge_color}; font-weight:800; font-size:0.8rem;">{badge_text} • Score: {active_meta['drift_score']}</span>
                    </div>
                    <div style="color:#94A3B8; font-size:0.83rem; margin-top:4px;">
                        Baseline: <strong style="color:#22C55E;">{active_meta['base_summary']}</strong> &nbsp;|&nbsp;
                        Production: <strong style="color:#EF4444;">{active_meta['prod_summary']}</strong> &nbsp;|&nbsp;
                        {active_meta['reason']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if pd.api.types.is_numeric_dtype(baseline_df[selected_feat]):
                fig = go.Figure()
                fig.add_trace(
                    go.Box(
                        x=baseline_df[selected_feat].dropna(),
                        name="Baseline (Train)",
                        marker_color="#22C55E",
                        boxmean=True,
                    )
                )
                fig.add_trace(
                    go.Box(
                        x=prod_df[selected_feat].dropna(),
                        name="Production Batch",
                        marker_color="#EF4444",
                        boxmean=True,
                    )
                )
                if st.session_state.healed_df is not None:
                    fig.add_trace(
                        go.Box(
                            x=st.session_state.healed_df[selected_feat].dropna(
                            ),
                            name="Self-Healed Batch",
                            marker_color="#38BDF8",
                            boxmean=True,
                        )
                    )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#070B14",
                    plot_bgcolor="#111827",
                    height=290,
                    xaxis_type="log",
                    xaxis_title=f"{selected_feat} (Log Scale for Clear Comparison)",
                    margin=dict(l=20, r=20, t=15, b=25),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                b_counts = (
                    baseline_df[selected_feat]
                    .fillna("MISSING")
                    .value_counts(normalize=True)
                    .reset_index()
                )
                b_counts.columns = [selected_feat, "Proportion"]
                b_counts["Dataset"] = "Baseline"

                p_counts = (
                    prod_df[selected_feat]
                    .fillna("MISSING")
                    .value_counts(normalize=True)
                    .reset_index()
                )
                p_counts.columns = [selected_feat, "Proportion"]
                p_counts["Dataset"] = "Production"

                frames = [b_counts, p_counts]
                if st.session_state.healed_df is not None:
                    h_counts = (
                        st.session_state.healed_df[selected_feat]
                        .fillna("MISSING")
                        .value_counts(normalize=True)
                        .reset_index()
                    )
                    h_counts.columns = [selected_feat, "Proportion"]
                    h_counts["Dataset"] = "Self-Healed"
                    frames.append(h_counts)

                comb = pd.concat(frames)
                fig = px.bar(
                    comb,
                    x=selected_feat,
                    y="Proportion",
                    color="Dataset",
                    barmode="group",
                    color_discrete_map={
                        "Baseline": "#22C55E",
                        "Production": "#EF4444",
                        "Self-Healed": "#38BDF8",
                    },
                    template="plotly_dark",
                )
                fig.update_layout(
                    paper_bgcolor="#070B14",
                    plot_bgcolor="#111827",
                    height=290,
                    margin=dict(l=20, r=20, t=15, b=25),
                )
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("🧊 3D Feature-Space Drift & Self-Healing Topology")
        st.caption(
            "Rotate and zoom the 3D manifold to inspect how corrupted production points (Red) diverge from Baseline (Green) and snap back after Auto-Heal (Cyan)."
        )

        num_cols = [
            c
            for c in baseline_df.columns
            if c in prod_df.columns
            and not c.lower().endswith("_id")
            and pd.api.types.is_numeric_dtype(baseline_df[c])
        ]
        if len(num_cols) >= 3:
            x_col, y_col, z_col = num_cols[0], num_cols[1], num_cols[2]
            b_sample = baseline_df[[x_col, y_col, z_col]].dropna().head(120)
            p_sample = prod_df[[x_col, y_col, z_col]].dropna().head(120)

            fig3d = go.Figure()
            fig3d.add_trace(
                go.Scatter3d(
                    x=b_sample[x_col],
                    y=b_sample[y_col],
                    z=b_sample[z_col],
                    mode="markers",
                    name="Baseline (Healthy)",
                    marker=dict(size=4.5, color="#22C55E", opacity=0.8),
                )
            )
            fig3d.add_trace(
                go.Scatter3d(
                    x=p_sample[x_col],
                    y=p_sample[y_col],
                    z=p_sample[z_col],
                    mode="markers",
                    name="Production (Drifted)",
                    marker=dict(
                        size=5.5, color="#EF4444", symbol="diamond", opacity=0.85
                    ),
                )
            )
            if st.session_state.healed_df is not None:
                h_sample = (
                    st.session_state.healed_df[[
                        x_col, y_col, z_col]].dropna().head(120)
                )
                fig3d.add_trace(
                    go.Scatter3d(
                        x=h_sample[x_col],
                        y=h_sample[y_col],
                        z=h_sample[z_col],
                        mode="markers",
                        name="Self-Healed Batch",
                        marker=dict(size=5, color="#38BDF8", opacity=0.85),
                    )
                )
            fig3d.update_layout(
                template="plotly_dark",
                paper_bgcolor="#070B14",
                height=440,
                margin=dict(l=0, r=0, t=10, b=0),
                scene=dict(
                    xaxis=dict(
                        title=x_col,
                        type="log",
                        backgroundcolor="#0F172A",
                        gridcolor="#1E293B",
                    ),
                    yaxis=dict(
                        title=y_col, backgroundcolor="#0F172A", gridcolor="#1E293B"
                    ),
                    zaxis=dict(
                        title=z_col, backgroundcolor="#0F172A", gridcolor="#1E293B"
                    ),
                ),
            )
            st.plotly_chart(fig3d, use_container_width=True)
            st.markdown("---")
        st.subheader("🛸 3D AWS Cloud Storage & Audit Vaults")
        st.markdown(
            """
            <style>
            .vault-3d {
                background: linear-gradient(145deg, #0B1120 0%, #111827 100%);
                border: 1px solid #1E3A5F;
                border-bottom: 4px solid #38BDF8;
                border-radius: 14px;
                padding: 16px 20px;
                box-shadow: 0 14px 30px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(56, 189, 248, 0.25);
                margin-bottom: 14px;
            }
            .s3-node-3d {
                background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
                border: 1px solid #38BDF8;
                border-left: 4px solid #22C55E;
                border-radius: 10px;
                padding: 10px 14px;
                margin-bottom: 8px;
                box-shadow: 0 6px 16px rgba(56, 189, 248, 0.15);
                transition: transform 0.2s ease;
            }
            .s3-node-3d:hover {
                transform: perspective(700px) rotateX(4deg) translateY(-2px);
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        tab1, tab2 = st.tabs(
            ["🗄️ 3D Amazon DynamoDB Audit Vault", "🪣 3D Amazon S3 Bucket Vault"]
        )
        with tab1:
            ddb_rows = fetch_dynamodb_history()
            if ddb_rows:
                ddb_df = pd.DataFrame(ddb_rows)
                ddb_df["Run #"] = range(len(ddb_df), 0, -1)
                fig_ddb3d = go.Figure(
                    data=[
                        go.Scatter3d(
                            x=ddb_df["Run #"],
                            y=ddb_df["health_score"],
                            z=ddb_df["drifted_count"],
                            mode="markers+lines",
                            text=ddb_df["scan_id"],
                            marker=dict(
                                size=8,
                                color=ddb_df["health_score"],
                                colorscale="RdYlGn",
                                cmin=0,
                                cmax=100,
                                opacity=0.9,
                            ),
                            line=dict(color="#38BDF8", width=3),
                        )
                    ]
                )
                fig_ddb3d.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#070B14",
                    height=300,
                    margin=dict(l=0, r=0, t=10, b=0),
                    scene=dict(
                        xaxis=dict(
                            title="Scan Run",
                            backgroundcolor="#0F172A",
                            gridcolor="#1E293B",
                        ),
                        yaxis=dict(
                            title="Health Score",
                            range=[0, 100],
                            backgroundcolor="#0F172A",
                            gridcolor="#1E293B",
                        ),
                        zaxis=dict(
                            title="Drifted Features",
                            backgroundcolor="#0F172A",
                            gridcolor="#1E293B",
                        ),
                    ),
                )
                st.plotly_chart(fig_ddb3d, use_container_width=True)
                st.markdown('<div class="vault-3d">', unsafe_allow_html=True)
                st.dataframe(
                    ddb_df.drop(columns=["Run #"]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.caption("No scans recorded in DynamoDB yet.")
        with tab2:
            s3_rows = list_s3_objects()
            if s3_rows:
                s3_df = pd.DataFrame(s3_rows)
                s3_df["Object #"] = range(len(s3_df), 0, -1)
                s3_df["Stage"] = s3_df["S3 Object Key"].apply(
                    lambda k: "Healed Batch" if k.startswith(
                        "healed-") else "Raw Batch"
                )
                s3_df["Stage Code"] = s3_df["Stage"].map(
                    {"Raw Batch": 1, "Healed Batch": 2}
                )

                fig_s3_3d = go.Figure(
                    data=[
                        go.Scatter3d(
                            x=s3_df["Object #"],
                            y=s3_df["Size (KB)"],
                            z=s3_df["Stage Code"],
                            mode="markers+lines",
                            text=s3_df["S3 Object Key"],
                            marker=dict(
                                size=9,
                                color=s3_df["Stage Code"],
                                colorscale=[[0, "#F59E0B"], [1, "#38BDF8"]],
                                symbol="diamond",
                                opacity=0.95,
                            ),
                            line=dict(color="#38BDF8", width=3),
                        )
                    ]
                )
                fig_s3_3d.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#070B14",
                    height=290,
                    margin=dict(l=0, r=0, t=10, b=0),
                    scene=dict(
                        xaxis=dict(
                            title="Upload #",
                            backgroundcolor="#0F172A",
                            gridcolor="#1E293B",
                        ),
                        yaxis=dict(
                            title="Size (KB)",
                            backgroundcolor="#0F172A",
                            gridcolor="#1E293B",
                        ),
                        zaxis=dict(
                            title="Pipeline Stage",
                            tickvals=[1, 2],
                            ticktext=["Raw S3", "Healed S3"],
                            backgroundcolor="#0F172A",
                            gridcolor="#1E293B",
                        ),
                    ),
                )
                st.plotly_chart(fig_s3_3d, use_container_width=True)

                for obj in s3_rows:
                    st.markdown(
                        f"""
                        <div class="s3-node-3d">
                            <strong style="color:#38BDF8;">📦 {obj['S3 Object Key']}</strong>
                            <span style="float:right; color:#94A3B8; font-size:0.82rem;">{obj['Size (KB)']} KB • {obj['Last Modified']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                st.markdown('<div class="vault-3d">', unsafe_allow_html=True)
                st.dataframe(
                    pd.DataFrame(s3_rows), use_container_width=True, hide_index=True
                )
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.caption("No objects uploaded to S3 yet.")
else:
    st.info(
        "👈 Select **Winter Holiday Surge** or upload your CSV files in the sidebar to begin."
    )
