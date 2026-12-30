import os
import wfdb
import numpy as np
import matplotlib.pyplot as plt

RECORD = "data/correct/slp01a"
SAVE_DIR = "eda_figures_mitbih"
os.makedirs(SAVE_DIR, exist_ok=True)

# -----------------------
# LOAD RECORD
# -----------------------
record = wfdb.rdrecord(RECORD)
annotation_st = wfdb.rdann(RECORD, "st-")

signals = record.p_signal
fs = record.fs
channels = record.sig_name

print("\n===== BASIC INFO =====")
print("Channels:", channels)
print("Sampling frequency:", fs)
print("Signal shape:", signals.shape)
print("Duration (seconds):", signals.shape[0] / fs)

# -----------------------
# PLOT RAW EEG
# -----------------------
eeg_index = channels.index("EEG (C4-A1)")
eeg = signals[:, eeg_index]

plt.figure(figsize=(12,4))
plt.plot(eeg[:fs*30])  # first 30 seconds
plt.title("Raw EEG (First 30 Seconds)")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "raw_eeg_30s.png"))
plt.close()

# -----------------------
# SLEEP STAGE INFO
# -----------------------
print("\n===== SLEEP STAGES =====")
print("Number of stage annotations:", len(annotation_st.aux_note))
print("Unique stages:", np.unique(annotation_st.aux_note))

unique, counts = np.unique(annotation_st.aux_note, return_counts=True)

plt.figure()
plt.bar(unique, counts)
plt.title("Sleep Stage Distribution")
plt.xlabel("Stage")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "stage_distribution.png"))
plt.close()

# -----------------------
# HYPNOGRAM (Stage over time)
# -----------------------
stage_labels = [s.strip() for s in annotation_st.aux_note]

plt.figure(figsize=(12,4))
plt.plot(stage_labels)
plt.title("Sleep Stage Over Epochs (Hypnogram)")
plt.xlabel("Epoch")
plt.ylabel("Stage")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "hypnogram.png"))
plt.close()


from scipy.signal import welch

epoch_len = 30  # seconds
samples_per_epoch = int(epoch_len * fs)

eeg_index = channels.index("EEG (C4-A1)")
eeg = signals[:, eeg_index]

num_epochs = len(stage_labels)

band_features = []

for i in range(num_epochs):
    start = i * samples_per_epoch
    end = start + samples_per_epoch
    segment = eeg[start:end]

    freqs, psd = welch(segment, fs, nperseg=1024)

    delta_mask = (freqs >= 0.5) & (freqs < 4)
    theta_mask = (freqs >= 4) & (freqs < 8)
    alpha_mask = (freqs >= 8) & (freqs < 13)
    beta_mask  = (freqs >= 13) & (freqs < 30)

    delta = np.trapezoid(psd[delta_mask], freqs[delta_mask])
    theta = np.trapezoid(psd[theta_mask], freqs[theta_mask])
    alpha = np.trapezoid(psd[alpha_mask], freqs[alpha_mask])
    beta  = np.trapezoid(psd[beta_mask], freqs[beta_mask])

    band_features.append([delta, theta, alpha, beta])

band_features = np.log(np.array(band_features) + 1e-8)

band_names = ["Delta (0.5–4 Hz)",
              "Theta (4–8 Hz)",
              "Alpha (8–13 Hz)",
              "Beta (13–30 Hz)"]

plt.figure(figsize=(10,5))

for i in range(band_features.shape[1]):
    plt.plot(band_features[:, i], alpha=0.8, label=band_names[i])

plt.title("EEG Bandpower Features Across Epochs")
plt.xlabel("Epoch")
plt.ylabel("Log Bandpower")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "bandpower_over_epochs.png"))
plt.close()

print("\nEDA complete. Check folder:", SAVE_DIR)


# -----------------------
# ECG EXTRACTION
# -----------------------
print("\n===== ECG PROCESSING =====")

# Find ECG channel
ecg_index = None
for i, name in enumerate(channels):
    if "ECG" in name:
        ecg_index = i
        break

if ecg_index is None:
    raise ValueError("ECG channel not found!")

ecg = signals[:, ecg_index]

# Simple R-peak detection using scipy
from scipy.signal import find_peaks

epoch_len = 30
samples_per_epoch = int(epoch_len * fs)

hrv_rmssd = []

for i in range(num_epochs):
    start = i * samples_per_epoch
    end = start + samples_per_epoch
    segment = ecg[start:end]

    # Find peaks (basic detection)
    peaks, _ = find_peaks(segment, distance=fs*0.4)

    if len(peaks) > 2:
        rr_intervals = np.diff(peaks) / fs
        rmssd = np.sqrt(np.mean(np.diff(rr_intervals)**2))
    else:
        rmssd = np.nan

    hrv_rmssd.append(rmssd)

hrv_rmssd = np.array(hrv_rmssd)

print("ECG epochs:", len(hrv_rmssd))
print("EEG epochs:", band_features.shape[0])

min_epochs = min(len(hrv_rmssd), band_features.shape[0])

hrv_rmssd = hrv_rmssd[:min_epochs]
band_features = band_features[:min_epochs]
epochs = np.arange(min_epochs)

plt.figure(figsize=(12,6))

plt.plot(epochs, band_features[:, 0], label="Delta Power")
plt.plot(epochs, hrv_rmssd, label="ECG RMSSD (HRV)")

plt.title("Synchronized EEG Delta Power and ECG HRV")
plt.xlabel("Epoch (30s)")
plt.ylabel("Magnitude")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "EEG_ECG_overlay.png"))
plt.close()


#overlay
fig, ax1 = plt.subplots(figsize=(12,6))

ax1.set_xlabel("Epoch (30s)")
ax1.set_ylabel("Delta Power")
ax1.plot(epochs, band_features[:, 0])
ax1.tick_params(axis='y')

ax2 = ax1.twinx()
ax2.set_ylabel("ECG RMSSD (HRV)")
ax2.plot(epochs, hrv_rmssd)
ax2.tick_params(axis='y')

plt.title("Epoch-Aligned EEG and ECG Dynamics")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "EEG_ECG_dual_axis.png"))
plt.close()

print("Expected duration (s):", min_epochs * 30)
print("Signal duration (s):", signals.shape[0] / fs)

fig, ax1 = plt.subplots(figsize=(12,6))

# EEG (left axis) — Blue
ax1.set_xlabel("Epoch (30 seconds each)")
ax1.set_ylabel("Delta Power (Log Bandpower)", color="tab:blue")
ax1.plot(epochs, band_features[:, 0], color="tab:blue", linewidth=2)
ax1.tick_params(axis='y', labelcolor="tab:blue")

# ECG (right axis) — Red
ax2 = ax1.twinx()
ax2.set_ylabel("ECG RMSSD (HRV)", color="tab:red")
ax2.plot(epochs, hrv_rmssd, color="tab:red", linewidth=2)
ax2.tick_params(axis='y', labelcolor="tab:red")

plt.title("Time-Aligned EEG Delta Power and ECG HRV Across Sleep")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "EEG_ECG_dual_axis_colored.png"))
plt.close()