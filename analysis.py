import pandas as pd
import numpy as np
from scipy import stats

# 1. Load Raw Data
df_raw = pd.read_csv("data_raw.csv")
print(f"Raw dataset shape: {df_raw.shape}")

# 2. Data Cleaning Pipeline
df = df_raw.copy()
df = df.drop_duplicates().reset_index(drop=True)
df["flight_date"] = pd.to_datetime(df["flight_date"], format="mixed", dayfirst=True).dt.strftime("%Y-%m-%d")
df.loc[(df["actual_tat_min"] < 15) | (df["actual_tat_min"] > 180), "actual_tat_min"] = np.nan
df["inbound_delay_min"] = df["inbound_delay_min"].fillna(df.groupby("rotation_leg")["inbound_delay_min"].transform("median"))
df["actual_tat_min"] = df["actual_tat_min"].fillna(df["scheduled_tat_min"] + 0.5)
df["load_factor_pct"] = df["load_factor_pct"].fillna(df["load_factor_pct"].median())
df["is_delayed"] = np.where(df["departure_delay_min"] > 15, "Yes", "No")
print(f"Clean dataset shape: {df.shape}")

# 3. Hypothesis Testing
early = df[df["rotation_leg"].isin([1, 2])]["departure_delay_min"]
late = df[df["rotation_leg"].isin([4, 5, 6])]["departure_delay_min"]
t1, p1 = stats.ttest_ind(late, early, equal_var=False)
print(f"H1 (Rotation Cascade): Early mean={early.mean():.2f}m, Late mean={late.mean():.2f}m, t={t1:.3f}, p={p1:.3e}")

tat_late_in = df[df["inbound_delay_min"] > 15]["actual_tat_min"]
tat_ontime_in = df[df["inbound_delay_min"] <= 15]["actual_tat_min"]
t2, p2 = stats.ttest_ind(tat_late_in, tat_ontime_in, equal_var=False)
print(f"H2 (Turnaround Bottleneck): On-time inbound TAT={tat_ontime_in.mean():.2f}m, Delayed inbound TAT={tat_late_in.mean():.2f}m, t={t2:.3f}, p={p2:.3e}")

ct = pd.crosstab(df["season_period"], df["is_delayed"])
chi2, p3, _, _ = stats.chi2_contingency(ct)
print(f"H3 (Season OTP Shift): chi2={chi2:.3f}, p={p3:.3e}")
