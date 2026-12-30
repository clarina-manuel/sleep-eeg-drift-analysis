import os
import wfdb
import numpy as np
import pandas as pd
from scipy.stats import entropy
import neurokit2 as nk

DATA_DIR = "/Users/clarina-manuel/Documents/sleep-research/mit-bih-polysomnographic-database-1.0.0"
WINDOW_SEC = 30

records = [
    "slp01a","slp01b","slp02a","slp02b",
    "slp03","slp04","slp14","slp16",
    "slp32","slp37","slp41","slp45",
    "slp48","slp59","slp60","slp66"
]

def preprocess_ecg(ecg_signal, fs):
    cleaned = nk.ecg_clean(ecg_signal, sampling_rate=fs)
    signals, info = nk.ecg_process(cleaned, sampling_rate=fs)
    return np.array(info["ECG_R_Peaks"])

def compute_ecg_metrics(record_name):

    record = wfdb.rdrecord(os.path.join(DATA_DIR, record_name))
    ecg = record.p_signal[:,0]
    fs = record.fs

    rpeaks = preprocess_ecg(ecg, fs)
    window_samples = fs * WINDOW_SEC
    n_windows = len(ecg) // window_samples

    rows = []

    for w in range(n_windows):
        start = w * window_samples
        end = start + window_samples

        r_in_window = rpeaks[(rpeaks >= start) & (rpeaks < end)]
        if len(r_in_window) < 5:
            continue

        rr = np.diff(r_in_window) / fs * 1000
        if len(rr) < 3:
            continue

        median_rr = np.median(rr)
        pvc = np.sum(rr < 0.8 * median_rr) / len(rr)
        rmssd = np.sqrt(np.mean(np.diff(rr)**2))

        hist, _ = np.histogram(rr, bins=10, density=True)
        rr_entropy = entropy(hist + 1e-6)
        max_jump = np.max(np.abs(np.diff(rr)))

        rows.append([pvc, rmssd, rr_entropy, max_jump])

    if not rows:
        return None

    df = pd.DataFrame(rows, columns=["PVC","RMSSD","Entropy","MaxJump"])

    # Z-score within night
    z_df = (df - df.mean()) / df.std()
    z_df = z_df.fillna(0)

    saii = z_df.sum(axis=1)

    return {
        "record": record_name,
        "mean_pvc": df["PVC"].mean(),
        "mean_rmssd": df["RMSSD"].mean(),
        "mean_entropy": df["Entropy"].mean(),
        "mean_maxjump": df["MaxJump"].mean(),
        "pct_high_saii": np.mean(saii > 2),
        "mean_saii_raw": saii.mean()
    }

rows = []
for r in records:
    print("Processing", r)
    metrics = compute_ecg_metrics(r)
    if metrics:
        rows.append(metrics)

ecg_df = pd.DataFrame(rows)
ecg_df.to_csv("ecg_night_metrics.csv", index=False)

print("Saved ecg_night_metrics.csv")
