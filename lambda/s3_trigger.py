import csv
import io
import json
import os
import urllib.parse
import uuid
from datetime import datetime, timezone
import boto3

s3_client = boto3.client("s3")
dynamodb = boto3.resource("dynamodb")
DDB_TABLE = os.getenv("DRIFTGUARD_DDB_TABLE", "DriftGuardScans")


def lambda_handler(event, context):
    """Triggered automatically when a production CSV batch is uploaded to Amazon S3."""
    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])

        response = s3_client.get_object(Bucket=bucket, Key=key)
        content = response["Body"].read().decode("utf-8")
        reader = csv.DictReader(io.StringIO(content))
        rows = list(reader)

        # Quick serverless null & unit-spike check
        total_rows = len(rows)
        null_payments = sum(1 for r in rows if not r.get("payment_mode"))
        unit_spikes = sum(1 for r in rows if float(
            r.get("distance_km") or 0) > 100)

        null_pct = round((null_payments / max(total_rows, 1)) * 100, 2)
        spike_pct = round((unit_spikes / max(total_rows, 1)) * 100, 2)
        status = "CRITICAL DRIFT" if (
            null_pct > 15 or spike_pct > 10) else "HEALTHY"
        health_score = max(0, int(100 - null_pct - spike_pct))

        scan_id = f"LAMBDA-{uuid.uuid4().hex[:8].upper()}"
        table = dynamodb.Table(DDB_TABLE)
        table.put_item(
            Item={
                "scan_id": scan_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "dataset_name": key,
                "health_score": health_score,
                "status": status,
                "drifted_count": int(null_pct > 15) + int(spike_pct > 10),
                "total_features": 5,
            }
        )

    return {"statusCode": 200, "body": json.dumps({"message": "DriftGuard Lambda scan complete"})}
