# 🛡️ DriftGuard AI — Autonomous ML Data-Drift & Self-Healing Platform

Built for **AWS Winter Hacks (Bharat Builds Tour — Dec 17–20, 2026)** by **SingleInstance**.

## Problem
In production ML pipelines, upstream schema updates or unit mismatches (e.g., meters logged instead of kilometers, or sudden `NULL` spikes) silently corrupt predictions without crashing code.

## Solution
**DriftGuard AI** monitors incoming production data batches against baseline training distributions, diagnoses root causes in plain English using **Amazon Bedrock**, and repairs corrupted datasets in one click.

## AWS Serverless Architecture
- **Amazon S3:** Stores baseline and production CSV batches and triggers serverless drift checks.
- **AWS Lambda (`lambda/s3_trigger.py`):** Event-driven serverless Python handler for automated drift detection.
- **Amazon Bedrock:** Generates human-readable root-cause analysis and remediation steps.
- **Amazon DynamoDB (`DriftGuardScans`):** Persists audit trails and historical data health scores.

## Tech Stack & Credits
- **Languages & Libraries:** Python, Streamlit, Pandas, NumPy, SciPy (Kolmogorov-Smirnov test), Plotly, Boto3.
- **AI Coding Tools Used:** Google Gemini (used for architecture brainstorming, boilerplate scaffolding, and documentation).

## Quickstart
```bash
pip install -r requirements.txt
python generate_samples.py
streamlit run app.py
```
# 🛡️ DriftGuard AI — Autonomous ML Data-Drift & Self-Healing Platform

Built for **AWS Winter Hacks (Bharat Builds Tour — Dec 17–20, 2026)** by **SingleInstance**.

## Problem
In production ML pipelines, upstream schema updates or unit mismatches (e.g., meters logged instead of kilometers, or sudden `NULL` spikes) silently corrupt predictions without crashing code.

## Solution
**DriftGuard AI** monitors incoming production data batches against baseline training distributions, diagnoses root causes in plain English using **Amazon Bedrock**, and repairs corrupted datasets in one click.

## AWS Serverless Architecture
- **Amazon S3:** Stores baseline and production CSV batches and triggers serverless drift checks.
- **AWS Lambda (`lambda/s3_trigger.py`):** Event-driven serverless Python handler for automated drift detection.
- **Amazon Bedrock:** Generates human-readable root-cause analysis and remediation steps.
- **Amazon DynamoDB (`DriftGuardScans`):** Persists audit trails and historical data health scores.

## Tech Stack & Credits
- **Languages & Libraries:** Python, Streamlit, Pandas, NumPy, SciPy (Kolmogorov-Smirnov test), Plotly, Boto3.
- **AI Coding Tools Used:** Google Gemini (used for architecture brainstorming, boilerplate scaffolding, and documentation).

## Quickstart
```bash
pip install -r requirements.txt
python generate_samples.py
streamlit run app.py
```
