import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import f_oneway, ttest_ind
import os

# -----------------------------------
# SETTINGS
# -----------------------------------
SAII_PATH = "src/ecg/saii_output.csv"
LATENT_PATH = "src/drift/vae_outputs/vae_outputs.npz"
OUTPUT_DIR = "src/correlation/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------------
# LOAD DATA
# -----------------------------------
print("Loading data...")
saii_df = pd.read_csv(SAII_PATH)
latent_data = np.load(LATENT_PATH)
mu_np = latent_data["latent_mu"]

# -----------------------------------
# COMPUTE LATENT DRIFT
# -----------------------------------
latent_diffs = np.diff(mu_np, axis=0)
drift = np.linalg.norm(latent_diffs, axis=1)

drift_df = pd.DataFrame({
    "window": np.arange(1, len(mu_np)),
    "Drift": drift
})

# -----------------------------------
# ALIGN WITH STAGE LABELS
# -----------------------------------
aligned_saii = saii_df[saii_df["window"] > 0].copy()

merged = pd.merge(
    aligned_saii,
    drift_df,
    on="window",
    how="inner"
)

print("Merged shape:", merged.shape)

print("\nColumns in merged dataframe:")
print(merged.columns)

# -----------------------------------
# LOAD STAGE LABELS
# -----------------------------------
stage_df = pd.read_csv("src/preprocessing/slp01a_stages.csv")

# Merge stage labels with drift
merged = pd.merge(
    stage_df,
    drift_df,
    on="window",
    how="inner"
)

print("Merged shape (stage + drift):", merged.shape)
print("Columns:", merged.columns)

# -----------------------------------
# CLEAN STAGES
# -----------------------------------
# Remove MT (movement time) if present
merged = merged[~merged["Stage"].isin(["MT"])]

stages = merged["Stage"].unique()

print("\nDrift by Sleep Stage")
print("-------------------------")

stage_means = {}

for stage in stages:
    stage_vals = merged.loc[merged["Stage"] == stage, "Drift"].values
    stage_means[stage] = stage_vals
    print(f"{stage}: mean = {np.mean(stage_vals):.4f}, n = {len(stage_vals)}")

# -----------------------------------
# ANOVA
# -----------------------------------
anova_result = f_oneway(*stage_means.values())
print("\nANOVA Result")
print(anova_result)

from scipy.stats import ttest_ind

# -----------------------------------
# MERGE SAII + STAGE + DRIFT
# -----------------------------------
full_merged = pd.merge(
    stage_df,
    drift_df,
    on="window",
    how="inner"
)

full_merged = pd.merge(
    full_merged,
    saii_df,
    on="window",
    how="inner"
)

# Remove movement and rare stages
full_merged = full_merged[~full_merged["Stage"].isin(["MT", "1", "W"])]

print("\nWithin-Stage SAII Effect")
print("------------------------------")

stages_to_test = ["2", "3", "4", "R"]

for stage in stages_to_test:

    stage_data = full_merged[full_merged["Stage"] == stage]

    if len(stage_data) < 10:
        print(f"{stage}: Not enough data")
        continue

    median_saii = stage_data["SAII"].median()

    high = stage_data[stage_data["SAII"] > median_saii]["Drift"]
    low  = stage_data[stage_data["SAII"] <= median_saii]["Drift"]

    t_stat, p_val = ttest_ind(high, low, equal_var=False)

    print(f"\nStage {stage}")
    print(f"High SAII mean drift: {high.mean():.4f}")
    print(f"Low SAII mean drift : {low.mean():.4f}")
    print(f"t = {t_stat:.4f}, p = {p_val:.4f}")

# -----------------------------------
# PLOT DISTRIBUTIONS
# -----------------------------------
plt.figure(figsize=(8,5))

for stage in stages:
    stage_vals = stage_means[stage]
    plt.hist(stage_vals, bins=30, alpha=0.4, label=stage)

plt.xlabel("Latent Drift")
plt.ylabel("Frequency")
plt.title("Drift Distribution by Sleep Stage")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "stage_drift_hist.png"), dpi=300)
plt.show()

# -----------------------------------
# BOX PLOT
# -----------------------------------
plt.figure(figsize=(6,5))
data_to_plot = [stage_means[s] for s in stages]
plt.boxplot(data_to_plot, labels=stages)
plt.ylabel("Latent Drift")
plt.title("Latent Drift by Sleep Stage")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "stage_drift_boxplot.png"), dpi=300)
plt.show()