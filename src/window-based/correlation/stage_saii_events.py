import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp
import os

# -----------------------------
# SETTINGS
# -----------------------------
SAII_PATH = "src/ecg/saii_output.csv"
LATENT_PATH = "src/drift/vae_outputs/vae_outputs.npz"
STAGES_PATH = "src/preprocessing/slp01a_stages.csv"
OUTPUT_DIR = "src/correlation/high_saii_events_stage"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Thresholds
SAII_THRESHOLD = 2.0  # high-SAII event threshold
PRE_WINDOWS = 10       # number of windows before event (30 s each)
POST_WINDOWS = 10      # number of windows after event

# -----------------------------
# LOAD DATA
# -----------------------------
print("Loading data...")
saii_df = pd.read_csv(SAII_PATH)
latent_data = np.load(LATENT_PATH)
mu_np = latent_data["latent_mu"]

# Compute latent drift
latent_diffs = np.diff(mu_np, axis=0)
drift = np.linalg.norm(latent_diffs, axis=1)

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

# Load sleep stages
stages_df = pd.read_csv(STAGES_PATH)
merged = pd.merge(
    merged,
    stages_df,
    on="window",
    how="left"
)

print(f"Merged shape (stage + drift): {merged.shape}")
unique_stages = merged["Stage"].unique()
print(f"Sleep stages found: {unique_stages}")

# -----------------------------
# FUNCTION TO ALIGN EVENTS
# -----------------------------
def align_events(stage_df, pre_windows, post_windows):
    """Return event-aligned drift matrix for a stage."""
    # Reset index so indexing is local to this stage
    stage_df = stage_df.reset_index(drop=True)
    event_idx = stage_df.index[stage_df["SAII"] > SAII_THRESHOLD].tolist()
    
    if len(event_idx) == 0:
        return None  # no events

    all_events = []
    for idx in event_idx:
        start = max(idx - pre_windows, 0)
        end = min(idx + post_windows + 1, len(stage_df))
        event_drift = stage_df["Drift"].iloc[start:end].values
        all_events.append(event_drift)

    # Pad events to same length
    max_len = pre_windows + post_windows + 1
    event_matrix = np.full((len(all_events), max_len), np.nan)
    for i, e in enumerate(all_events):
        event_matrix[i, :len(e)] = e

    return event_matrix

# -----------------------------
# ANALYZE STAGES
# -----------------------------
for stage in unique_stages:
    stage_df = merged[merged["Stage"] == stage]
    event_matrix = align_events(stage_df, PRE_WINDOWS, POST_WINDOWS)
    
    if event_matrix is None:
        print(f"No high-SAII events found in stage {stage}")
        continue
    
    # Compute mean and SEM
    mean_drift = np.nanmean(event_matrix, axis=0)
    sem_drift = np.nanstd(event_matrix, axis=0) / np.sqrt(np.sum(~np.isnan(event_matrix), axis=0))
    
    # Pre/during/post means
    pre_mean = np.nanmean(event_matrix[:, :PRE_WINDOWS], axis=1)
    event_mean = np.nanmean(event_matrix[:, PRE_WINDOWS:PRE_WINDOWS+1], axis=1)
    post_mean = np.nanmean(event_matrix[:, PRE_WINDOWS+1:], axis=1)
    baseline_mean = np.nanmean(stage_df["Drift"].values)
    
    # T-tests
    t_pre = ttest_1samp(pre_mean, baseline_mean, nan_policy='omit')
    t_event = ttest_1samp(event_mean, baseline_mean, nan_policy='omit')
    t_post = ttest_1samp(post_mean, baseline_mean, nan_policy='omit')

    print(f"\nStage {stage} (n_events = {len(event_matrix)})")
    print(f"Pre-event mean drift : {np.nanmean(pre_mean):.4f}")
    print(f"Event mean drift     : {np.nanmean(event_mean):.4f}")
    print(f"Post-event mean drift: {np.nanmean(post_mean):.4f}")
    print(f"Baseline mean drift  : {baseline_mean:.4f}")
    print(f"Pre vs baseline  : t = {t_pre.statistic:.4f}, p = {t_pre.pvalue:.4f}")
    print(f"Event vs baseline: t = {t_event.statistic:.4f}, p = {t_event.pvalue:.4f}")
    print(f"Post vs baseline : t = {t_post.statistic:.4f}, p = {t_post.pvalue:.4f}")

    # Save CSV per stage
    np.savetxt(os.path.join(OUTPUT_DIR, f"stage_{stage}_event_aligned_drift.csv"), event_matrix, delimiter=",")
    
    # Plot
    x_axis = np.arange(-PRE_WINDOWS, POST_WINDOWS + 1)
    plt.figure(figsize=(8,4))
    for e in event_matrix:
        plt.plot(x_axis, e, color='gray', alpha=0.5)
    plt.plot(x_axis, mean_drift, color='purple', linewidth=2, label="Mean Drift")
    plt.fill_between(x_axis, mean_drift - sem_drift, mean_drift + sem_drift, color='purple', alpha=0.3)
    plt.axvline(0, color='red', linestyle='--', label="High-SAII Event")
    plt.xlabel("Window Relative to Event")
    plt.ylabel("Latent Drift")
    plt.title(f"Stage {stage}: Event-Aligned Drift")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"stage_{stage}_event_aligned_drift.png"), dpi=300)
    plt.close()

print(f"\nSaved all stage-stratified event-aligned drift CSVs and plots to {OUTPUT_DIR}")