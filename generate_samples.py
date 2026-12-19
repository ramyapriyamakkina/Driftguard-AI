import os
import numpy as np
import pandas as pd

os.makedirs("sample_data", exist_ok=True)
np.random.seed(42)

n_rows = 1000

# 1. Clean Baseline Training Dataset
baseline_df = pd.DataFrame({
    "order_id": [f"ORD-{10000 + i}" for i in range(n_rows)],
    "distance_km": np.round(np.random.normal(loc=5.5, scale=1.8, size=n_rows).clip(0.5, 20.0), 2),
    "order_value": np.round(np.random.normal(loc=450, scale=120, size=n_rows).clip(100, 1500), 2),
    "prep_time_mins": np.round(np.random.normal(loc=18, scale=4, size=n_rows).clip(5, 45), 1),
    "payment_mode": np.random.choice(["UPI", "CARD", "COD"], size=n_rows, p=[0.6, 0.25, 0.15]),
    "city_tier": np.random.choice(["Tier-1", "Tier-2", "Tier-3"], size=n_rows, p=[0.5, 0.35, 0.15]),
})
baseline_df.to_csv("sample_data/baseline_train.csv", index=False)

# 2. Corrupted Production Dataset (Silent Pipeline Drift)
prod_df = baseline_df.copy()
prod_df["order_id"] = [f"ORD-{20000 + i}" for i in range(n_rows)]

# Drift 1: Unit mismatch bug (km -> meters on 60% of rows)
mask_unit_bug = np.random.rand(n_rows) < 0.60
prod_df.loc[mask_unit_bug,
            "distance_km"] = prod_df.loc[mask_unit_bug, "distance_km"] * 1000

# Drift 2: Sudden NULL spike in payment_mode (45% missing due to API schema change)
mask_null_bug = np.random.rand(n_rows) < 0.45
prod_df.loc[mask_null_bug, "payment_mode"] = np.nan

# Drift 3: Slight inflation shift in order_value
prod_df["order_value"] = np.round(prod_df["order_value"] * 1.15, 2)

prod_df.to_csv("sample_data/prod_corrupted.csv", index=False)
print("Generated sample_data/baseline_train.csv and sample_data/prod_corrupted.csv")
