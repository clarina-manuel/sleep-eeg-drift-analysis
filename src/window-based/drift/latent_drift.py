import numpy as np
import matplotlib.pyplot as plt
import wfdb
import os

# -----------------------------
# SETTINGS
# -----------------------------
RECORD_NAME = "slp01a"
DATA_DIR = "data/correct"

# -----------------------------
# Load latent embeddings
# -----------------------------
data = np.load("src/drift/vae_outputs/vae_outputs.npz")
mu_np = data["latent_mu"]

# -----------------------------
# Load hypnogram from WFDB
# -----------------------------
record_path = os.path.join(DATA_DIR, RECORD_NAME)
annotation = wfdb.rdann(record_path, "st-")

# Robust sleep stage mapping
stages = []
for s in annotation.aux_note[:len(mu_np)]:
    label = s.strip()

    if "W" in label:
        stages.append(0)
    elif "1" in label:
        stages.append(1)
    elif "2" in label:
        stages.append(2)
    elif "3" in label or "4" in label:
        stages.append(3)
    elif "R" in label:
        stages.append(4)
    else:
        stages.append(np.nan)

stages = np.array(stages, dtype=float)

print("Unique stage values:", np.unique(stages))

# -----------------------------
# Optional smoothing function
# -----------------------------
def smooth(x, window=5):
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window)/window, mode='same')

# -----------------------------
# Latent Drift Calculation
# -----------------------------
latent_diffs = np.diff(mu_np, axis=0)
drift_magnitude = np.linalg.norm(latent_diffs, axis=1)
smoothed_drift = smooth(drift_magnitude, window=5)

# -----------------------------
# Plot Drift Alone
# -----------------------------
plt.figure(figsize=(8,4))
plt.plot(smoothed_drift, color='purple')
plt.xlabel("Epoch Index")
plt.ylabel("Drift Magnitude")
plt.title("Latent Drift Over Time")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("latent_drift.png", dpi=300, bbox_inches="tight")
plt.close()

# -----------------------------
# Overlay Drift with Hypnogram
# -----------------------------
fig, ax1 = plt.subplots(figsize=(10,5))

# Drift
ax1.plot(smoothed_drift, color='purple', label="Latent Drift")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Drift Magnitude")
ax1.grid(alpha=0.3)

# Hypnogram
ax2 = ax1.twinx()
ax2.step(range(len(stages)-1), stages[:-1],
         where="mid", color="black", linewidth=2)
ax2.set_ylabel("Sleep Stage")
ax2.invert_yaxis()
ax2.set_yticks([0,1,2,3,4])
ax2.set_yticklabels(["W","N1","N2","N3","REM"])

plt.title("Latent Drift with Hypnogram Overlay")
plt.tight_layout()
plt.savefig("latent_drift_overlay.png", dpi=300, bbox_inches="tight")
plt.close()

# -----------------------------
# Print Drift Summary
# -----------------------------
print("Latent Drift Summary:")
print("Mean drift:", np.mean(drift_magnitude))
print("Max drift:", np.max(drift_magnitude))
print("Min drift:", np.min(drift_magnitude))