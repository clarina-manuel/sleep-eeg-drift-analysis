import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import ttest_1samp

PRE_WINDOWS = 10
POST_WINDOWS = 10

stage_dir = "src/correlation/high_saii_events_stage"
output_dir = "src/correlation/predictive_profiles"
os.makedirs(output_dir, exist_ok=True)

for file in os.listdir(stage_dir):
    if not file.endswith(".csv"):
        continue

    stage = file.split("_")[1]

    event_matrix = np.loadtxt(os.path.join(stage_dir, file), delimiter=",")

    if event_matrix.ndim == 1:
        event_matrix = event_matrix[np.newaxis, :]

    n_events = event_matrix.shape[0]

    if n_events < 3:
        print(f"Skipping Stage {stage} (n too small)")
        continue

    x_axis = np.arange(-PRE_WINDOWS, POST_WINDOWS + 1)
    mean_profile = np.nanmean(event_matrix, axis=0)

    # Baseline = mean of far pre-event windows (-10 to -6)
    baseline = np.nanmean(event_matrix[:, :5])

    p_values = []
    for i in range(event_matrix.shape[1]):
        col = event_matrix[:, i]
        t, p = ttest_1samp(col, baseline, nan_policy="omit")
        p_values.append(p)

    p_values = np.array(p_values)

    # ---- PLOT ----
    plt.figure(figsize=(8,5))
    plt.plot(x_axis, mean_profile, linewidth=2)
    plt.axvline(0, linestyle='--')

    # Mark significant windows
    sig_mask = p_values < 0.05
    plt.scatter(x_axis[sig_mask],
                mean_profile[sig_mask],
                s=80)

    plt.title(f"Stage {stage} — Predictive Drift Profile")
    plt.xlabel("Window Relative to High-SAII Event")
    plt.ylabel("Mean Drift")
    plt.tight_layout()

    save_path = os.path.join(output_dir, f"stage_{stage}_predictive_profile.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved: {save_path}")

print("\nAll predictive plots saved to:", output_dir)