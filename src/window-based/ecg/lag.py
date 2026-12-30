import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

# -------------------------------
# CONFIG
# -------------------------------
DATA_DIR = "src/window-based"
DRIFT_FILE = os.path.join(DATA_DIR, "drift/vae_outputs/vae_outputs.npz")
SAII_FILE = os.path.join(DATA_DIR, "ecg/saii_output.csv")
OUTPUT_DIR = "src/correlation"
WINDOW_SEC = 30
MAX_LAG_WINDOWS = 10  # +/-10 windows
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------
# LOAD DATA
# -------------------------------
print("Loading VAE latent drift...")
data = np.load(DRIFT_FILE)
mu_np = data["latent_mu"]  # shape: (total_epochs, latent_dim)

print("Computing latent drift...")
latent_diffs = np.diff(mu_np, axis=0)
drift = np.linalg.norm(latent_diffs, axis=1)

drift_df = pd.DataFrame({
    "window": np.arange(1, len(mu_np)),
    "Drift": drift
})

print("Loading SAII data...")
saii_df = pd.read_csv(SAII_FILE)  # assume columns: subject_id, window, SAII

# -------------------------------
# PREPARE RESULTS TABLE
# -------------------------------
results = []

# -------------------------------
# PER-SUBJECT ANALYSIS
# -------------------------------
subjects = saii_df["subject_id"].unique()
print(f"Found {len(subjects)} subjects: {subjects}")

for subj in subjects:
    subj_saii = saii_df[saii_df["subject_id"] == subj].copy()
    
    # Align windows (drop window 0 for drift)
    aligned_saii = subj_saii[subj_saii["window"] > 0].copy()
    merged = pd.merge(aligned_saii, drift_df, on="window", how="inner")
    
    if merged.empty:
        print(f"No overlapping windows for subject {subj}, skipping...")
        continue

    # Zero-lag correlation
    r0, p0 = pearsonr(merged["Drift"], merged["SAII"])

    # -------------------------------
    # LAG ANALYSIS (NEGATIVE AND POSITIVE)
    # -------------------------------
    lag_stats = []
    for lag in range(-MAX_LAG_WINDOWS, MAX_LAG_WINDOWS + 1):
        shifted_drift = merged["Drift"].shift(lag)
        valid = ~shifted_drift.isna()
        if valid.sum() < 5:
            continue  # skip if too few points

        r, p = pearsonr(shifted_drift[valid], merged["SAII"][valid])
        lag_stats.append((lag, r, p))
    
    # Find peak positive lag correlation
    peak_lag, peak_r, peak_p = max(lag_stats, key=lambda x: x[1] if x[0]>=0 else -np.inf)

    # Save results
    results.append({
        "subject_id": subj,
        "zero_lag_r": r0,
        "zero_lag_p": p0,
        "peak_pos_lag": peak_lag,
        "peak_pos_r": peak_r,
        "peak_pos_p": peak_p,
        "num_windows": len(merged)
    })

    # -------------------------------
    # PLOT
    # -------------------------------
    plt.figure(figsize=(12,4))
    plt.plot(merged["window"], merged["SAII"], label="SAII")
    plt.plot(merged["window"], merged["Drift"], label="Latent Drift")
    plt.title(f"Subject {subj} - SAII vs Latent Drift")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"saii_drift_subject_{subj}.png"))
    plt.close()

# -------------------------------
# SAVE RESULTS
# -------------------------------
results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(OUTPUT_DIR, "lag_analysis_all_subjects.csv"), index=False)

print("Analysis complete! Results saved to lag_analysis_all_subjects.csv")
print(results_df)
