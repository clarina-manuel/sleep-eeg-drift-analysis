import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import neurokit2 as nk
from scipy.stats import entropy, pearsonr
import wfdb

# --------------------------------------------------
# PARAMETERS
# --------------------------------------------------
sampling_rate = 250           # ECG sampling rate
window_length_sec = 30        # window length (match EEG epochs)
max_lag = 10                  # max lag for correlation analysis
data_dir = "mit-bih-polysomnographic-database-1.0.0"  # folder containing .dat/.hea files
vae_dir = "latent_outputs"          # folder with vae_outputs.npz per subject
output_dir = "src/window-based/ecg"
os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------------
# FUNCTIONS
# --------------------------------------------------
def preprocess_ecg(ecg_signal, sampling_rate):
    cleaned = nk.ecg_clean(ecg_signal, sampling_rate=sampling_rate)
    signals, info = nk.ecg_process(cleaned, sampling_rate=sampling_rate)
    rpeaks = np.array(info["ECG_R_Peaks"])
    return cleaned, signals, rpeaks

def compute_window_features(ecg_signal, rpeaks, sampling_rate, window_samples):
    n_windows = len(ecg_signal) // window_samples
    results = []
    for w in range(n_windows):
        start = w * window_samples
        end = start + window_samples
        r_in_window = rpeaks[(rpeaks >= start) & (rpeaks < end)]
        if len(r_in_window) < 5:
            continue
        rr_intervals = np.diff(r_in_window) / sampling_rate * 1000  # ms
        if len(rr_intervals) < 3:
            continue
        median_rr = np.median(rr_intervals)
        pvc_count = np.sum(rr_intervals < 0.8 * median_rr)
        pvc_burden = pvc_count / len(rr_intervals)
        rmssd = np.sqrt(np.mean(np.diff(rr_intervals) ** 2))
        hist, _ = np.histogram(rr_intervals, bins=10, density=True)
        rr_entropy = entropy(hist + 1e-6)
        max_rr_jump = np.max(np.abs(np.diff(rr_intervals)))
        results.append([w, pvc_burden, rmssd, rr_entropy, max_rr_jump])
    df = pd.DataFrame(results, columns=["window","PVC_burden","RMSSD","RR_entropy","Max_RR_jump"])
    return df

def compute_saii(df):
    features = ["PVC_burden", "RMSSD", "RR_entropy", "Max_RR_jump"]
    for f in features:
        std = df[f].std()
        if std == 0:
            df[f + "_z"] = 0
        else:
            df[f + "_z"] = (df[f] - df[f].mean()) / std
    df["SAII"] = df[[f + "_z" for f in features]].sum(axis=1)
    return df

def extract_saii(ecg_signal, sampling_rate, window_length_sec, subject_id):
    window_samples = window_length_sec * sampling_rate
    cleaned, signals, rpeaks = preprocess_ecg(ecg_signal, sampling_rate)
    feature_df = compute_window_features(ecg_signal, rpeaks, sampling_rate, window_samples)
    if feature_df.empty:
        return None
    saii_df = compute_saii(feature_df)
    saii_df["subject_id"] = subject_id
    saii_df["window"] = saii_df["window"] + 1  # optional: align with EEG
    return saii_df

# --------------------------------------------------
# PROCESS ALL SUBJECTS
# --------------------------------------------------
all_saii = []
lag_results = []

record_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".dat")])

for rec_file in record_files:
    subject_id = os.path.splitext(rec_file)[0]
    record_path = os.path.join(data_dir, subject_id)
    vae_path = os.path.join(vae_dir, f"{subject_id}_latent.npz")  # assumes subject-specific VAE
    try:
        # --- Load ECG ---
        record = wfdb.rdrecord(record_path)
        ecg_signal = record.p_signal[:, 0]
        saii_df = extract_saii(ecg_signal, sampling_rate, window_length_sec, subject_id)
        if saii_df is None or saii_df.empty:
            print(f"No valid windows for {subject_id}")
            continue

        # --- Load latent drift ---
        if not os.path.exists(vae_path):
            print(f"No VAE output found for {subject_id}, skipping")
            continue
        vae_data = np.load(vae_path)
        mu_np = vae_data["latent_mu"]
        latent_diffs = np.diff(mu_np, axis=0)
        drift = np.linalg.norm(latent_diffs, axis=1)
        drift_df = pd.DataFrame({"window": np.arange(1,len(mu_np)), "Drift": drift})

        # --- Merge SAII and drift ---
        merged = pd.merge(saii_df, drift_df, on="window", how="inner")
        if merged.empty:
            continue

        # --- Correlation ---
        r, p = pearsonr(merged["Drift"], merged["SAII"])
        print(f"{subject_id} | Pearson r={r:.3f}, p={p:.5f}")

        # --- Lag analysis ---
        subject_lags = {"subject_id": subject_id}
        for lag in range(-max_lag, max_lag+1):
            shifted_drift = merged["Drift"].shift(lag)
            valid = ~shifted_drift.isna()
            if valid.sum() < 3:
                subject_lags[lag] = np.nan
                continue
            r_lag, p_lag = pearsonr(shifted_drift[valid], merged["SAII"][valid])
            subject_lags[lag] = r_lag
        lag_results.append(subject_lags)

        # --- Save merged per subject ---
        merged.to_csv(os.path.join(output_dir, f"saii_drift_{subject_id}.csv"), index=False)

        # --- Plot ---
        plt.figure(figsize=(12,4))
        plt.plot(merged["window"], merged["SAII"], label="SAII")
        plt.plot(merged["window"], merged["Drift"], label="Latent Drift")
        plt.legend()
        plt.title(f"{subject_id} - SAII vs Drift")
        plt.xlabel("Window")
        plt.ylabel("Value")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"saii_drift_plot_{subject_id}.png"))
        plt.close()

        all_saii.append(merged)

    except Exception as e:
        print(f"Failed {subject_id}: {e}")

# --------------------------------------------------
# SAVE AGGREGATED RESULTS
# --------------------------------------------------
if all_saii:
    final_df = pd.concat(all_saii, ignore_index=True)
    final_df.to_csv(os.path.join(output_dir, "saii_drift_all_subjects.csv"), index=False)
    print(f"All subjects SAII + Drift saved to saii_drift_all_subjects.csv")

if lag_results:
    lag_df = pd.DataFrame(lag_results)
    lag_df.to_csv(os.path.join(output_dir, "lag_analysis_all_subjects.csv"), index=False)
    print(f"Lag correlations saved to lag_analysis_all_subjects.csv")
