import os
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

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
    page_title="DriftGuard AI | Winter ML Reliability & Self-Healing",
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
        background-color: #070B14;
        color: #F1F5F9;
    }
    .hero-banner {
        background: linear-gradient(90deg, #0F172A 0%, #1E293B 50%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 18px;
    }
    .metric-card {
        background: linear-gradient(145deg, #111827 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    }
    .metric-title {
        font-size: 0.8rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .metric-value {
        font-size: 2.1rem;
        font-weight: 800;
        margin-top: 6px;
    }
    .ai-box {
        background: linear-gradient(145deg, #0F172A 0%, #172033 100%);
        border: 1px solid #1E3A5F;
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 18px 20px;
        line-height: 1.65;
        font-size: 0.95rem;
    }
    .ai-box code {
        background-color: #1E293B;
        color: #38BDF8;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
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
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:4px;">
            <svg width="42" height="42" viewBox="0 0 64 64" fill="none" xmlns="http://w3.org">
                <defs>
                    <linearGradient id="shieldGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#38BDF8"/>
                        <stop offset="100%" stop-color="#6366F1"/>
                    </linearGradient>
                </defs>
                <path d="M32 4L10 14V30C10 45.5 19.4 58.6 32 62C44.6 58.6 54 45.5 54 30V14L32 4Z" fill="#0F172A" stroke="url(#shieldGrad)" stroke-width="4"/>
                <path d="M20 34L27 25L34 38L44 22" stroke="#38BDF8" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
                <circle cx="44" cy="22" r="3.5" fill="#22C55E"/>
            </svg>
            <div>
                <div style="font-size:1.35rem; font-weight:800; color:#F8FAFC; line-height:1.1;">DriftGuard AI</div>
                <div style="font-size:0.75rem; color:#38BDF8; letter-spacing:0.04em;">WINTER ML SHIELD</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Autonomous ML Data-Drift & Self-Healing")
    st.divider()

    if aws_info["connected"]:
        st.success("AWS Cloud Active")
        st.caption(f"S3: {aws_info['bucket']}  •  DB: {aws_info['table']}")
    else:
        st.warning("Run `moto_server -p 4566` to connect AWS")

    st.markdown("### 1. Pipeline Data Source")
    data_mode = st.radio(
        "Select source:",
        ["❄️ Winter Holiday Surge (Demo)", "Upload Custom CSV Files"],
        index=0,
    )

    baseline_df = None
    prod_df = None
    dataset_label = "winter_holiday_batch.csv"

    if data_mode == "❄️ Winter Holiday Surge (Demo)":
        if os.path.exists("sample_data/baseline_train.csv") and os.path.exists("sample_data/prod_corrupted.csv"):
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
    st.markdown("### 2. Architecture Stack")
    st.markdown(
        "- **Amazon S3** (Batch Storage)\n"
        "- **AWS Lambda** (Event Trigger)\n"
        "- **Amazon Bedrock** (Root Cause)\n"
        "- **Amazon DynamoDB** (Audit Log)"
    )
    components.html(
        """
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      body { margin: 0; overflow: hidden; background: #050811; font-family: 'Segoe UI', sans-serif; }
      #canvas-container {
        position: relative;
        width: 100%;
        height: 250px;
        border-radius: 16px;
        border: 1px solid rgba(56, 189, 248, 0.35);
        box-shadow: 0 0 35px rgba(56, 189, 248, 0.18), inset 0 0 40px rgba(99, 102, 241, 0.15);
        overflow: hidden;
        background: radial-gradient(circle at center, #0F172A 0%, #050811 100%);
      }
      .overlay {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        text-align: center;
        z-index: 10;
        pointer-events: none;
        width: 90%;
      }
      .badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.15);
        border: 1px solid rgba(56, 189, 248, 0.5);
        color: #38BDF8;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 10px;
      }
      h1 {
        margin: 0;
        font-size: 34px;
        font-weight: 900;
        background: linear-gradient(90deg, #F8FAFC, #38BDF8, #818CF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 4px 24px rgba(56, 189, 248, 0.3);
      }
      p {
        margin: 8px auto 0 auto;
        max-width: 680px;
        color: #CBD5E1;
        font-size: 14px;
        line-height: 1.5;
      }
    </style>
    <script src="https://cloudflare.com"></script>
    </head>
    <body>
      <div id="canvas-container">
        <div class="overlay">
          <div class="badge">❄️ AWS WINTER HACKS • AUTONOMOUS 3D ML SHIELD</div>
          <h1>DriftGuard AI — 3D Reliability Console</h1>
          <p>
            Interactive 3D telemetry, statistical drift detection, Amazon Bedrock diagnosis & 1-click self-healing for winter logistics pipelines.
          </p>
        </div>
      </div>
      <script>
        const container = document.getElementById('canvas-container');
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(60, container.clientWidth / container.clientHeight, 0.1, 1000);
        camera.position.z = 6;

        const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        renderer.setSize(container.clientWidth, container.clientHeight);
        container.appendChild(renderer.domElement);

        // 3D Holographic Core Icosahedron
        const geo = new THREE.IcosahedronGeometry(2.1, 1);
        const mat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.35 });
        const core = new THREE.Mesh(geo, mat);
        scene.add(core);

        // Outer 3D Ring
        const ringGeo = new THREE.TorusGeometry(3.1, 0.03, 16, 100);
        const ringMat = new THREE.MeshBasicMaterial({ color: 0x818cf8, transparent: true, opacity: 0.5 });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.rotation.x = 1.1;
        scene.add(ring);

        // 3D Winter Data Particles
        const pGeo = new THREE.BufferGeometry();
        const pCount = 260;
        const pos = new Float32Array(pCount * 3);
        for (let i = 0; i < pCount * 3; i++) {
          pos[i] = (Math.random() - 0.5) * 14;
        }
        pGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        const pMat = new THREE.PointsMaterial({ color: 0x38bdf8, size: 0.06, transparent: true, opacity: 0.85 });
        const particles = new THREE.Points(pGeo, pMat);
        scene.add(particles);

        let mouseX = 0, mouseY = 0;
        document.addEventListener('mousemove', (e) => {
          mouseX = (e.clientX / window.innerWidth - 0.5) * 1.5;
          mouseY = (e.clientY / window.innerHeight - 0.5) * 1.5;
        });

        function animate() {
          requestAnimationFrame(animate);
          core.rotation.y += 0.006;
          core.rotation.x += 0.003;
          ring.rotation.z -= 0.008;
          particles.rotation.y += 0.0015;
          camera.position.x += (mouseX - camera.position.x) * 0.05;
          camera.position.y += (-mouseY - camera.position.y) * 0.05;
          camera.lookAt(scene.position);
          renderer.render(scene, camera);
        }
        animate();

        window.addEventListener('resize', () => {
          camera.aspect = container.clientWidth / container.clientHeight;
          camera.updateProjectionMatrix();
          renderer.setSize(container.clientWidth, container.clientHeight);
        });
      </script>
    </body>
    </html>
    """,
        height=260,
    )


if baseline_df is not None and prod_df is not None:
    if st.button("🚀 Run S3 Ingestion, Drift Scan & AI Diagnosis", type="primary", use_container_width=True):
        with st.spinner("Ingesting batch to Amazon S3, running KS-Test drift engine & logging to DynamoDB..."):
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

    if "latest_report" in st.session_state:
        report = st.session_state.latest_report
        ai_res = st.session_state.latest_ai
        s3_res = st.session_state.latest_s3
        ddb_res = st.session_state.latest_ddb

        st.caption(
            f"✅ Synced to Amazon S3 & DynamoDB  •  Scan ID: **{ddb_res['item']['scan_id']}**"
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

            st.markdown("### 🩹 Autonomous Self-Healing")
            if st.button("✨ Auto-Heal Corrupted Batch & Sync to S3", use_container_width=True):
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
                    baseline_df, st.session_state.healed_df)
                st.success(
                    f"Repaired! Health Score: {report['health_score']}/100 → {post_heal_report['health_score']}/100 ({post_heal_report['status']}) • Saved to S3"
                )
                for act in st.session_state.heal_actions:
                    st.markdown(f"- {act}")

                csv_buffer = st.session_state.healed_df.to_csv(
                    index=False).encode("utf-8")
                st.download_button(label="⬇️ Download Repaired Production CSV",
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
            selected_feat = st.selectbox(
                "Select feature to inspect:",
                [f["feature"] for f in report["features"]],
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
                    height=310,
                    xaxis_type="log",
                    xaxis_title=f"{selected_feat} (Log Scale for Clear Comparison)",
                    margin=dict(l=20, r=20, t=20, b=30),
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

                frames = [b_counts, p_counts]
                if st.session_state.healed_df is not None:
                    h_counts = st.session_state.healed_df[selected_feat].fillna(
                        "MISSING").value_counts(normalize=True).reset_index()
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
                        "Baseline": "#22C55E", "Production": "#EF4444", "Self-Healed": "#38BDF8"},
                    template="plotly_dark",
                )
                fig.update_layout(
                    paper_bgcolor="#070B14",
                    plot_bgcolor="#111827",
                    height=310,
                    margin=dict(l=20, r=20, t=20, b=30),
                )
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("🧊 3D Feature-Space Drift & Self-Healing Topology")
        st.caption(
            "Rotate and zoom the 3D manifold to inspect how corrupted production points (Red) diverge from Baseline (Green) and snap back after Auto-Heal (Cyan)."
        )

        num_cols = [
            c for c in baseline_df.columns
            if c in prod_df.columns and not c.lower().endswith("_id") and pd.api.types.is_numeric_dtype(baseline_df[c])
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
                    marker=dict(size=5.5, color="#EF4444",
                                symbol="diamond", opacity=0.85),
                )
            )
            if st.session_state.healed_df is not None:
                h_sample = st.session_state.healed_df[[
                    x_col, y_col, z_col]].dropna().head(120)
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
                    xaxis=dict(title=x_col, type="log",
                               backgroundcolor="#0F172A", gridcolor="#1E293B"),
                    yaxis=dict(title=y_col, backgroundcolor="#0F172A",
                               gridcolor="#1E293B"),
                    zaxis=dict(title=z_col, backgroundcolor="#0F172A",
                               gridcolor="#1E293B"),
                ),
            )
            st.plotly_chart(fig3d, use_container_width=True)

        st.markdown("---")
        tab1, tab2 = st.tabs(
            ["🗄️ Live Amazon DynamoDB Audit Table", "🪣 Live Amazon S3 Bucket Objects"])
        with tab1:
            ddb_rows = fetch_dynamodb_history()
            if ddb_rows:
                st.dataframe(pd.DataFrame(ddb_rows),
                             use_container_width=True, hide_index=True)
            else:
                st.caption("No scans recorded in DynamoDB yet.")
        with tab2:
            s3_rows = list_s3_objects()
            if s3_rows:
                st.dataframe(pd.DataFrame(s3_rows),
                             use_container_width=True, hide_index=True)
            else:
                st.caption("No objects uploaded to S3 yet.")
else:
    st.info("👈 Select **Winter Holiday Surge** or upload your CSV files in the sidebar to begin.")
