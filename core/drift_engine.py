import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def analyze_drift(baseline_df: pd.DataFrame, prod_df: pd.DataFrame) -> dict:
    """Compare baseline and production DataFrames to detect statistical & schema drift."""
    common_cols = [
        col for col in baseline_df.columns
        if col in prod_df.columns and not col.lower().endswith("_id")
    ]

    feature_reports = []
    drifted_count = 0
    total_null_spike = 0.0

    for col in common_cols:
        base_series = baseline_df[col]
        prod_series = prod_df[col]

        base_null_pct = round(base_series.isna().mean() * 100, 2)
        prod_null_pct = round(prod_series.isna().mean() * 100, 2)
        null_diff = round(prod_null_pct - base_null_pct, 2)

        is_drifted = False
        drift_score = 0.0
        reason = "Healthy"

        if pd.api.types.is_numeric_dtype(base_series) and pd.api.types.is_numeric_dtype(prod_series):
            base_clean = base_series.dropna()
            prod_clean = prod_series.dropna()

            if len(base_clean) > 0 and len(prod_clean) > 0:
                ks_stat, p_value = ks_2samp(base_clean, prod_clean)
                drift_score = round(float(ks_stat), 3)

                base_mean = round(float(base_clean.mean()), 2)
                prod_mean = round(float(prod_clean.mean()), 2)

                if ks_stat > 0.20 or null_diff > 10.0:
                    is_drifted = True
                    if prod_mean > base_mean * 10:
                        reason = f"Extreme scale shift (Mean: {base_mean} -> {prod_mean})"
                    elif null_diff > 10.0:
                        reason = f"Null spike (+{null_diff}%)"
                    else:
                        reason = f"Distribution shift (KS={drift_score}, Mean: {base_mean} -> {prod_mean})"
            else:
                base_mean, prod_mean = 0.0, 0.0
                is_drifted = True
                drift_score = 1.0
                reason = "All values missing in production"

            feature_reports.append({
                "feature": col,
                "type": "Numerical",
                "drifted": is_drifted,
                "drift_score": drift_score,
                "base_summary": f"Mean: {base_mean}",
                "prod_summary": f"Mean: {prod_mean}",
                "base_null_pct": base_null_pct,
                "prod_null_pct": prod_null_pct,
                "reason": reason,
            })

        else:
            # Categorical distribution comparison
            base_dist = base_series.fillna(
                "MISSING").value_counts(normalize=True)
            prod_dist = prod_series.fillna(
                "MISSING").value_counts(normalize=True)

            all_cats = set(base_dist.index).union(set(prod_dist.index))
            tvd = 0.5 * sum(abs(base_dist.get(c, 0.0) -
                            prod_dist.get(c, 0.0)) for c in all_cats)
            drift_score = round(float(tvd), 3)

            if tvd > 0.15 or null_diff > 10.0:
                is_drifted = True
                if null_diff > 10.0:
                    reason = f"Null spike (+{null_diff}% missing values)"
                else:
                    reason = f"Category shift (TVD={drift_score})"

            top_base = base_dist.index[0] if len(base_dist) > 0 else "N/A"
            top_prod = prod_dist.index[0] if len(prod_dist) > 0 else "N/A"

            feature_reports.append({
                "feature": col,
                "type": "Categorical",
                "drifted": is_drifted,
                "drift_score": drift_score,
                "base_summary": f"Top: {top_base}",
                "prod_summary": f"Top: {top_prod}",
                "base_null_pct": base_null_pct,
                "prod_null_pct": prod_null_pct,
                "reason": reason,
            })

        if is_drifted:
            drifted_count += 1
        if null_diff > 0:
            total_null_spike += null_diff

    total_features = max(len(common_cols), 1)
    drift_ratio = drifted_count / total_features
    health_score = max(
        0, int(round(100 - (drift_ratio * 70) - min(total_null_spike * 0.5, 30))))

    status = "HEALTHY"
    if health_score < 50:
        status = "CRITICAL DRIFT"
    elif health_score < 80:
        status = "MODERATE DRIFT"

    return {
        "health_score": health_score,
        "status": status,
        "total_features": total_features,
        "drifted_count": drifted_count,
        "avg_null_spike": round(total_null_spike / total_features, 2),
        "features": feature_reports,
    }
