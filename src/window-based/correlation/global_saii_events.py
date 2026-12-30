import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp
import os

# -----------------------------
# SETTINGS
# -----------------------------
SAII_PATH = "src/window-based/ecg/saii_output.csv"
LATENT_PATH = "src/window-based/drift/vae_outputs/vae_outputs.npz"
OUTPUT_DIR = "src/window-based/correlation/high_saii_events"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Thresholds
SAII_THRESHOLD = 2.0  # high-SAII event threshold
PRE_WINDOWS = 10       # number of windows before event (30 s each)
POST_WINDOWS = 10      # number of windows after event

# -----------------------------
# LOAD DATA
# -----------------------------
saii_df = pd.read_csv(SAII_PATH)
latent_data = np.load(LATENT_PATH)
mu_np = latent_data["latent_mu"]

# Compute latent drift
latent_diffs = np.diff(mu_np, axis=0)
drift = np.linalg.norm(latent_diffs, axis=1)

# Create dataframe aligned with SAII
drift_df = pd.DataFrame({
    "window": np.arange(1, len(mu_np)),
    "Drift": drift
})

merged = pd.merge(
    saii_df[saii_df["window"] > 0],
    drift_df,
    on="window",
    how="inner"
)

print(f"Merged shape: {merged.shape}")

# -----------------------------
# IDENTIFY HIGH-SAII EVENTS
# -----------------------------
event_windows = merged.index[merged["SAII"] > SAII_THRESHOLD].tolist()
print(f"Number of high-SAII events: {len(event_windows)}")

# -----------------------------
# EXTRACT PRE/DURING/POST DRIFT
# -----------------------------
all_events = []

for idx in event_windows:
    start = max(idx - PRE_WINDOWS, 0)
    end = min(idx + POST_WINDOWS + 1, len(merged))
    event_drift = merged["Drift"].iloc[start:end].values
    all_events.append(event_drift)

# Pad events to same length
max_len = PRE_WINDOWS + POST_WINDOWS + 1
event_matrix = np.full((len(all_events), max_len), np.nan)

for i, e in enumerate(all_events):
    event_matrix[i, :len(e)] = e

# -----------------------------
# COMPUTE MEAN AND SEM
# -----------------------------
mean_drift = np.nanmean(event_matrix, axis=0)
sem_drift = np.nanstd(event_matrix, axis=0) / np.sqrt(np.sum(~np.isnan(event_matrix), axis=0))

x_axis = np.arange(-PRE_WINDOWS, POST_WINDOWS + 1)

# -----------------------------
# PLOT EVENT-ALIGNED DRIFT
# -----------------------------
plt.figure(figsize=(10,5))
for e in event_matrix:
    plt.plot(x_axis, e, color='gray', alpha=0.5)
plt.plot(x_axis, mean_drift, color='purple', linewidth=2, label="Mean Drift")
plt.fill_between(x_axis, mean_drift - sem_drift, mean_drift + sem_drift, color='purple', alpha=0.3)
plt.axvline(0, color='red', linestyle='--', label="High-SAII Event")
plt.xlabel("Window Relative to Event")
plt.ylabel("Latent Drift")
plt.title("Latent Drift Before/During/After High-SAII Events")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "event_aligned_drift.png"), dpi=300)
plt.show()

# -----------------------------
# PRE/DURING/POST STATISTICS
# -----------------------------
pre_mean = np.nanmean(event_matrix[:, :PRE_WINDOWS], axis=1)
event_mean = np.nanmean(event_matrix[:, PRE_WINDOWS:PRE_WINDOWS+1], axis=1)
post_mean = np.nanmean(event_matrix[:, PRE_WINDOWS+1:], axis=1)
baseline_mean = np.nanmean(merged["Drift"].values)

print("\nDrift Summary")
print("------------------------")
print(f"Pre-event: mean = {np.mean(pre_mean):.4f}")
print(f"Event    : mean = {np.mean(event_mean):.4f}")
print(f"Post-event: mean = {np.mean(post_mean):.4f}")
print(f"Baseline : mean = {baseline_mean:.4f}\n")

# T-tests vs baseline
t_pre = ttest_1samp(pre_mean, baseline_mean, nan_policy='omit')
t_event = ttest_1samp(event_mean, baseline_mean, nan_policy='omit')
t_post = ttest_1samp(post_mean, baseline_mean, nan_policy='omit')

print("Statistical Tests vs Baseline")
print(f"Pre vs Baseline  : t = {t_pre.statistic:.4f}, p = {t_pre.pvalue:.4f}")
print(f"Event vs Baseline: t = {t_event.statistic:.4f}, p = {t_event.pvalue:.4f}")
print(f"Post vs Baseline : t = {t_post.statistic:.4f}, p = {t_post.pvalue:.4f}")

baseline_std = np.nanstd(merged["Drift"].values)

plt.figure(figsize=(10,5))

# individual events
for e in event_matrix:
    plt.plot(x_axis, e, color='gray', alpha=0.3)

# mean drift
plt.plot(x_axis, mean_drift, color='purple', linewidth=3, label="Mean Latent Drift")

# SEM band
plt.fill_between(
    x_axis,
    mean_drift - sem_drift,
    mean_drift + sem_drift,
    color='purple',
    alpha=0.25
)

# baseline band
plt.axhspan(
    baseline_mean - baseline_std,
    baseline_mean + baseline_std,
    color='green',
    alpha=0.15,
    label="Baseline Drift Range"
)

# highlight pre-event region
plt.axvspan(
    -PRE_WINDOWS,
    -1,
    color='orange',
    alpha=0.15,
    label="Pre-Event Window"
)

# event marker
plt.axvline(
    0,
    color='red',
    linestyle='--',
    linewidth=2,
    label="High-SAII Event"
)

plt.xlabel("Windows Relative to High-SAII Event")
plt.ylabel("Latent Drift Magnitude")
plt.title("Latent Neural Drift Precedes Arrhythmogenic Risk Events")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_DIR, "event_aligned_drift_enhanced.png"), dpi=300)
plt.show()

# -----------------------------
# SAVE EVENT-ALIGNED DRIFT
# -----------------------------
np.savetxt(os.path.join(OUTPUT_DIR, "event_aligned_drift.csv"), event_matrix, delimiter=",")
print(f"Saved event-aligned drift CSV to: {OUTPUT_DIR}")