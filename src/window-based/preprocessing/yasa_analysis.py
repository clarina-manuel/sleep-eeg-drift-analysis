import os
import numpy as np
import matplotlib.pyplot as plt
import wfdb
import yasa

# ==============================
# SETTINGS
# ==============================

RECORD_NAME = "slp01a"   # your record
DATA_DIR = "data/correct"
SAVE_DIR = "metrics/yasa_outputs"
os.makedirs(SAVE_DIR, exist_ok=True)

# ==============================
# LOAD SIGNAL AND STAGES
# ==============================

record_path = os.path.join(DATA_DIR, RECORD_NAME)
record = wfdb.rdrecord(record_path)
annotation = wfdb.rdann(record_path, "st-")

signals = record.p_signal
fs = record.fs
channels = record.sig_name

# Extract EEG
eeg_index = channels.index("EEG (C4-A1)")
eeg = signals[:, eeg_index]

# Clean and map sleep stages
stage_labels = [s.strip().replace("\x00", "") for s in annotation.aux_note]

stage_map = {
    "W": "W",
    "1": "N1",
    "2": "N2",
    "3": "N3",
    "4": "N3",
    "R": "R",
    "M": "W"
}

hypno_str_epochs = np.array([stage_map.get(s, "W") for s in stage_labels])
num_epochs = len(hypno_str_epochs)

print("Number of epochs:", num_epochs)
print("Unique stages:", np.unique(hypno_str_epochs))

# ==============================
# TIME-RESOLVED BANDPOWER
# ==============================

epoch_len = 30  # seconds
samples_per_epoch = int(epoch_len * fs)

band_names = ["Delta", "Theta", "Alpha", "Sigma", "Beta", "Gamma"]
band_features = {name: [] for name in band_names}

for i in range(num_epochs):
    start = i * samples_per_epoch
    end = start + samples_per_epoch
    segment = eeg[start:end]

    # Ensure segment length matches epoch_len
    if len(segment) < samples_per_epoch:
        segment = np.pad(segment, (0, samples_per_epoch - len(segment)), mode="edge")

    # YASA expects 2D array: (n_channels, n_samples)
    segment_2d = segment.reshape(1, -1)

    bp = yasa.bandpower(segment_2d, sf=fs, relative=True)
    
    # Append each band's relative power
    for name in band_names:
        band_features[name].append(bp[name].values[0])

# Convert to arrays
for name in band_names:
    band_features[name] = np.array(band_features[name])

# ==============================
# PLOT BANDPOWER OVER TIME
# ==============================

plt.figure(figsize=(12,6))
for name in band_names:
    plt.plot(band_features[name], alpha=0.8, label=name)

plt.title("EEG Relative Bandpower Across Epochs")
plt.xlabel("Epoch")
plt.ylabel("Relative Power")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "bandpower_over_epochs_yasa.png"))
plt.show()

print("Time-resolved bandpower plot saved to:", SAVE_DIR)