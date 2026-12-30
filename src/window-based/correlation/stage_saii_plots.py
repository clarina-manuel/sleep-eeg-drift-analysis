import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# -----------------------------
# SETTINGS
# -----------------------------
OUTPUT_DIR = "src/correlation/high_saii_events_stage_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

STAGES = ['4', '3', '2', 'W', '1', 'MT', 'R']
PRE_WINDOWS = 10
POST_WINDOWS = 10

# -----------------------------
# LOAD EVENT-ALIGNED DRIFT CSVs
# -----------------------------
# Assuming you saved each stage as: "stage_{stage}_events.csv"
stage_event_matrices = {}
for stage in STAGES:
    stage_file = os.path.join("src/correlation/high_saii_events_stage", f"stage_{stage}_event_aligned_drift.csv")
    if os.path.exists(stage_file):
        stage_event_matrices[stage] = np.loadtxt(stage_file, delimiter=",")
    else:
        stage_event_matrices[stage] = None  # no events for this stage

# -----------------------------
# PLOT SUBPLOTS
# -----------------------------
n_stages = len(STAGES)
fig, axes = plt.subplots(n_stages, 1, figsize=(10, 3*n_stages), sharex=True)

x_axis = np.arange(-PRE_WINDOWS, POST_WINDOWS + 1)

for i, stage in enumerate(STAGES):
    ax = axes[i]
    event_matrix = stage_event_matrices[stage]
    
    if event_matrix is None or np.all(np.isnan(event_matrix)):
        ax.text(0.5, 0.5, f"No high-SAII events for stage {stage}", 
                horizontalalignment='center', verticalalignment='center', fontsize=12)
        ax.set_ylabel("Drift")
        ax.grid(alpha=0.3)
        continue

    # Plot all individual event traces
    for e in event_matrix:
        ax.plot(x_axis, e, color='gray', alpha=0.3)
    
    # Compute mean ± SEM
    mean_drift = np.nanmean(event_matrix, axis=0)
    sem_drift = np.nanstd(event_matrix, axis=0) / np.sqrt(np.sum(~np.isnan(event_matrix), axis=0))
    
    ax.plot(x_axis, mean_drift, color='purple', linewidth=2, label="Mean Drift")
    ax.fill_between(x_axis, mean_drift - sem_drift, mean_drift + sem_drift, color='purple', alpha=0.3)
    ax.axvline(0, color='red', linestyle='--', label="High-SAII Event")
    
    ax.set_ylabel("Drift")
    ax.set_title(f"Stage {stage} (n_events={event_matrix.shape[0]})")
    ax.grid(alpha=0.3)
    ax.legend(loc='upper right')

axes[-1].set_xlabel("Window Relative to Event")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "stage_stratified_event_drift.png"), dpi=300)
plt.show()