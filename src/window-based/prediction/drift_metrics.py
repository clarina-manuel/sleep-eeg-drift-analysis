import numpy as np
from scipy.signal import welch

def extract_drift_features(latent_traj):
    features = {}

    # Step drift
    step_sizes = np.linalg.norm(np.diff(latent_traj, axis=0), axis=1)
    features["mean_step"] = np.mean(step_sizes)
    features["std_step"] = np.std(step_sizes)
    features["max_step"] = np.max(step_sizes)
    features["p90_step"] = np.percentile(step_sizes, 90)
    features["path_length"] = np.sum(step_sizes)

    # Latent variance
    latent_var = np.var(latent_traj, axis=0)
    features["mean_var"] = np.mean(latent_var)
    features["max_var"] = np.max(latent_var)
    features["sum_var"] = np.sum(latent_var)

    # Distance from centroid
    centroid = np.mean(latent_traj, axis=0)
    dist_centroid = np.linalg.norm(latent_traj - centroid, axis=1)
    features["mean_dist_centroid"] = np.mean(dist_centroid)
    features["std_dist_centroid"] = np.std(dist_centroid)
    features["max_dist_centroid"] = np.max(dist_centroid)

    # Acceleration
    accel = np.diff(latent_traj, n=2, axis=0)
    accel_mag = np.linalg.norm(accel, axis=1)
    features["mean_accel"] = np.mean(accel_mag)
    features["max_accel"] = np.max(accel_mag)
    features["std_accel"] = np.std(accel_mag)

    # Autocorrelation
    def lag1_autocorr(x):
        if len(x) < 2:
            return 0
        return np.corrcoef(x[:-1], x[1:])[0,1]

    autocorrs = [lag1_autocorr(latent_traj[:,i]) for i in range(latent_traj.shape[1])]
    features["mean_autocorr"] = np.mean(autocorrs)
    features["min_autocorr"] = np.min(autocorrs)

    # Spectral features
    hf_powers = []
    for i in range(latent_traj.shape[1]):
        f, Pxx = welch(latent_traj[:, i])
        hf_powers.append(np.sum(Pxx[f > 0.1]))
    features["mean_hf_power"] = np.mean(hf_powers)

    return features

import os
import numpy as np
import pandas as pd

# ---- PATHS ----
LATENT_DIR = "latent_outputs"
SAII_CSV = "src/window-based/ecg/saii_drift_all_subjects.csv"
OUTPUT_CSV = "drift_feature_matrix.csv"

# Load SAII
saii_df = pd.read_csv(SAII_CSV)

# Make sure column names are correct
print("SAII columns:", saii_df.columns)

saii_lookup = dict(zip(saii_df["subject_id"], saii_df["SAII"]))

rows = []

for file in os.listdir(LATENT_DIR):
    if not file.endswith(".npz"):
        continue

    # Example: slp48_latent.npz → slp48
    subject_id = file.replace("_latent.npz", "")

    if subject_id not in saii_lookup:
        print(f"Skipping {subject_id} — no SAII score found")
        continue

    latent_path = os.path.join(LATENT_DIR, file)

    with np.load(latent_path) as data:
        latent_traj = data[data.files[0]].astype(float)

    # If you saved as: np.savez(..., latent=z)
    #latent_traj = data["latent"]

    features = extract_drift_features(latent_traj)

    features["subject_id"] = subject_id
    features["saii_score"] = saii_lookup[subject_id]

    rows.append(features)

# ---- Create DataFrame ----
if len(rows) == 0:
    raise ValueError("No matching subject IDs found. Check naming.")

feature_df = pd.DataFrame(rows)

# Reorder columns
cols = ["subject_id", "saii_score"] + \
       [c for c in feature_df.columns if c not in ["subject_id", "saii_score"]]

feature_df = feature_df[cols]

feature_df.to_csv(OUTPUT_CSV, index=False)

print("Feature matrix built!")
print("Shape:", feature_df.shape)
print(feature_df.head())