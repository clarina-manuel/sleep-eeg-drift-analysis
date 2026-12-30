import os
import numpy as np
import wfdb
from collections import Counter
from scipy.stats import entropy
from scipy.signal import find_peaks

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = "data/correct/"
SAMPLING_RATE = 250  # Most PSG records use 250 Hz (check header)

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------

def compute_rr_features(r_locs, fs):
    rr_intervals = np.diff(r_locs) / fs  # seconds

    mean_rr = np.mean(rr_intervals)
    sdnn = np.std(rr_intervals)
    rmssd = np.sqrt(np.mean(np.diff(rr_intervals)**2))

    rr_var = np.var(rr_intervals)
    max_rr_jump = np.max(np.abs(np.diff(rr_intervals)))

    # pNN50
    diff_rr = np.abs(np.diff(rr_intervals))
    pnn50 = np.sum(diff_rr > 0.05) / len(diff_rr)

    # Entropy
    hist, _ = np.histogram(rr_intervals, bins=30)
    rr_entropy = entropy(hist + 1e-8)

    return {
        "mean_rr": mean_rr,
        "sdnn": sdnn,
        "rmssd": rmssd,
        "rr_variance": rr_var,
        "max_rr_jump": max_rr_jump,
        "pnn50": pnn50,
        "rr_entropy": rr_entropy
    }


def compute_ectopic_features(symbols):
    beat_counts = Counter(symbols)
    total_beats = len(symbols)

    pvc_burden = beat_counts.get('V', 0) / total_beats
    apc_burden = beat_counts.get('A', 0) / total_beats
    lbbb_burden = beat_counts.get('L', 0) / total_beats
    rbbb_burden = beat_counts.get('R', 0) / total_beats
    fusion_burden = beat_counts.get('F', 0) / total_beats

    return {
        "pvc_burden": pvc_burden,
        "apc_burden": apc_burden,
        "lbbb_burden": lbbb_burden,
        "rbbb_burden": rbbb_burden,
        "fusion_burden": fusion_burden
    }


def compute_poincare(rr_intervals):
    rr_n = rr_intervals[:-1]
    rr_n1 = rr_intervals[1:]

    sd1 = np.sqrt(np.var(rr_n1 - rr_n) / 2)
    sd2 = np.sqrt(2*np.var(rr_n) - (sd1**2))

    return {
        "sd1": sd1,
        "sd2": sd2,
        "sd1_sd2_ratio": sd1 / (sd2 + 1e-8)
    }


# -----------------------------
# MAIN FEATURE EXTRACTION
# -----------------------------

def extract_ecg_features(record_name):

    record_path = os.path.join(DATA_DIR, record_name)

    # Load ECG signal
    record = wfdb.rdrecord(record_path)
    print(record.sig_name)

    ecg = record.p_signal[:, 0]  # usually first channel is ECG
    fs = record.fs

    # Load beat annotations (.ecg file)
    annotation = wfdb.rdann(record_path, 'ecg')
    r_locs = annotation.sample
    symbols = annotation.symbol

    # RR features
    rr_features = compute_rr_features(r_locs, fs)
    rr_intervals = np.diff(r_locs) / fs

    # Ectopic burden
    ectopic_features = compute_ectopic_features(symbols)

    # Poincaré features
    poincare_features = compute_poincare(rr_intervals)

    # Heart rate features
    heart_rate = 60 / rr_intervals
    mean_hr = np.mean(heart_rate)
    hr_std = np.std(heart_rate)

    # Combine everything
    features = {
        "mean_hr": mean_hr,
        "hr_std": hr_std,
        **rr_features,
        **ectopic_features,
        **poincare_features
    }

    return features


# -----------------------------
# RUN EXAMPLE
# -----------------------------

if __name__ == "__main__":
    record_name = "slp01a"  # example record
    features = extract_ecg_features(record_name)

    print("\nExtracted ECG Features:")
    for k, v in features.items():
        print(f"{k}: {v:.5f}")