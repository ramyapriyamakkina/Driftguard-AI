import numpy as np
import pandas as pd


def heal_dataset(baseline_df: pd.DataFrame, prod_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Automatically repair unit spikes, extreme outliers, and missing values using baseline stats."""
    healed_df = prod_df.copy()
    actions_taken = []

    for col in baseline_df.columns:
        if col not in healed_df.columns or col.lower().endswith("_id"):
            continue

        base_series = baseline_df[col]
        prod_series = healed_df[col]

        if pd.api.types.is_numeric_dtype(base_series) and pd.api.types.is_numeric_dtype(prod_series):
            base_median = base_series.median()
            base_max = base_series.max()

            # Detect 100x-1000x unit mismatch (e.g., meters instead of km)
            unit_spike_mask = healed_df[col] > (base_max * 20)
            spike_count = int(unit_spike_mask.sum())
            if spike_count > 0:
                healed_df.loc[unit_spike_mask, col] = np.round(
                    healed_df.loc[unit_spike_mask, col] / 1000.0, 2)
                actions_taken.append(
                    f"Fixed {spike_count} unit-mismatch outliers in `{col}` (rescaled by 1/1000)."
                )

            # Impute missing numeric values with baseline median
            null_count = int(healed_df[col].isna().sum())
            if null_count > 0:
                healed_df[col] = healed_df[col].fillna(base_median)
                actions_taken.append(
                    f"Imputed {null_count} missing values in `{col}` with baseline median ({base_median}).")

        else:
            # Impute missing categorical values with baseline mode
            null_count = int(healed_df[col].isna().sum())
            if null_count > 0:
                base_mode = base_series.mode(
                )[0] if not base_series.mode().empty else "UNKNOWN"
                healed_df[col] = healed_df[col].fillna(base_mode)
                actions_taken.append(
                    f"Repaired {null_count} null values in `{col}` using baseline mode ('{base_mode}').")

    if not actions_taken:
        actions_taken.append(
            "No critical anomalies required repair; dataset verified clean.")

    return healed_df, actions_taken
