❄️ DriftGuard AI — Winter ML Data-Drift & 3D Self-Healing Platform

Built for AWS Winter Hacks (Bharat Builds Tour — Dec 17–20, 2026) by SingleInstance.

Winter Theme & Problem Statement

During the winter holiday rush and seasonal fog disruptions, logistics and emergency delivery ML models face sudden upstream data corruption—such as routing API patches logging distances in meters instead of kilometers, or peak-traffic checkout timeouts injecting NULL values. These silent data failures degrade ETA and routing predictions without crashing application code.

Key Features

• Interactive 3D Feature-Space Drift Topology: Rotatable 3D Plotly manifold visualizing how corrupted production data points (Red) diverge from baseline training distributions (Green) and snap back into alignment after self-healing (Cyan).
• Statistical Drift Engine: Computes Kolmogorov-Smirnov (KS) tests for numerical columns, Total Variation Distance (TVD) for categorical shifts, null-spike anomalies, and an overall Data Health Score (0–100).
• GenAI Root-Cause Diagnosis (Amazon Bedrock): Translates statistical anomalies into plain-English engineering root causes and remediation steps.
• 1-Click Autonomous Self-Healing: Automatically rescales unit-mismatch outliers, imputes missing values from baseline distributions, and syncs repaired CSV batches back to Amazon S3.
• Live AWS Audit Trail (Amazon S3 & Amazon DynamoDB): Real-time bucket object explorer and DynamoDB scan history table built directly into the console.

AWS Architecture & Open-Source Tooling

• Amazon S3 (boto3): Stores raw winter production batches and self-healed datasets (driftguard-ai-ramya-2026).
• Amazon DynamoDB (boto3): Persists scan audit logs and historical data health scores (DriftGuardScans).
• AWS Lambda (lambda/s3_trigger.py): Event-driven serverless Python handler triggered on S3 object creation.
• Amazon Bedrock: Generates human-readable root-cause diagnosis and remediation advice.
• AWS Open-Source Emulation (Moto / LocalStack compatible): Runs real AWS boto3 S3 and DynamoDB endpoints both locally and in cloud deployments for zero-latency reproducibility.

Tech Stack & Credits

• Languages & Libraries: Python, Streamlit, Pandas, NumPy, SciPy, Plotly (2D & 3D WebGL visualizations), Boto3, Moto.
• AI Coding Tools Used: Google Gemini (used for architecture brainstorming, boilerplate scaffolding, and documentation).

Quickstart

bash
pip install -r requirements.txt
python generate_samples.py
streamlit run app.py
Use code with caution.