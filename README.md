# ❄️ DriftGuard AI — Winter ML Data-Drift & Self-Healing Platform

Built for **AWS Winter Hacks (Bharat Builds Tour — Dec 17–20, 2026)** by **SingleInstance**.

## Winter Theme & Problem Statement
During the **winter holiday rush and seasonal fog disruptions**, logistics and emergency delivery ML models face sudden upstream data corruption—such as routing API patches logging distances in meters instead of kilometers, or peak-traffic gateway timeouts injecting `NULL` values. These silent data failures degrade ETA and routing predictions without crashing code.

## Solution
**DriftGuard AI** monitors incoming production batches against baseline training distributions, diagnoses upstream root causes in plain English using **Amazon Bedrock**, and repairs corrupted datasets in one click before syncing clean data back to **Amazon S3**.

## AWS Architecture & Open-Source Tooling
- **Amazon S3 (`boto3`):** Stores raw winter production batches and repaired datasets (`driftguard-ai-ramya-2026`).
- **Amazon DynamoDB (`boto3`):** Persists scan audit logs and historical data health scores (`DriftGuardScans`).
- **AWS Lambda (`lambda/s3_trigger.py`):** Event-driven serverless handler triggered on S3 object creation.
- **Amazon Bedrock:** Generates plain-English root-cause diagnosis and remediation steps.
- **Local AWS Cloud Emulation (`moto_server` / LocalStack compatible):** Runs real AWS `boto3` S3 & DynamoDB endpoints locally on port `4566` for zero-latency testing and reproducibility.

## Tech Stack & Credits
- **Languages & Libraries:** Python, Streamlit, Pandas, NumPy, SciPy (Kolmogorov-Smirnov test), Plotly, Boto3, Moto.
- **AI Coding Tools Used:** Google Gemini (used for architecture brainstorming, boilerplate scaffolding, and documentation).

## How to Run Locally
```bash
pip install -r requirements.txt
python generate_samples.py

# Terminal 1: Start local AWS S3 & DynamoDB server
moto_server -p 4566

# Terminal 2: Launch DriftGuard AI console
streamlit run app.py
```
