# preprocess_mitbih.py

import numpy as np
import wfdb
from scipy.signal import welch, butter, filtfilt

# -------------------------------------------------
# Bandpower (same as before)
# -------------------------------------------------

def compute_bandpower_epoch(epoch_data, fs):

    bands = [
        (0.5, 4),   # delta
        (4, 8),     # theta
        (8, 12),    # alpha
        (12, 16),   # sigma
        (16, 30)    # beta
    ]

    band_powers = []

    for ch in range(epoch_data.shape[0]):
        freqs, psd = welch(epoch_data[ch], fs=fs, nperseg=256)
        ch_powers = []
        for low, high in bands:
            mask = (freqs >= low) & (freqs <= high)
            ch_powers.append(psd[mask].mean())
        band_powers.append(ch_powers)

    return np.array(band_powers)


# -------------------------------------------------
# Basic bandpass filter (EEG)
# -------------------------------------------------

def bandpass_filter(signal, fs, low=0.3, high=35):

    nyq = 0.5 * fs
    b, a = butter(4, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)


# -------------------------------------------------
# Load MIT-BIH PSG record
# -------------------------------------------------

def load_mitbih_psg(
    record_path,
    eeg_channel_index=0,   # adjust after inspection
    epoch_length=30
):

    # Load raw signals
    record = wfdb.rdrecord(record_path)
    signals = record.p_signal
    fs = record.fs
    channel_names = record.sig_name

    print("Channels:", channel_names)
    print("Sampling frequency:", fs)

    # Extract EEG channel
    eeg = signals[:, eeg_channel_index]

    # Filter EEG
    eeg = bandpass_filter(eeg, fs)

    # Load sleep stage annotations
    st_ann = wfdb.rdann(record_path, "st")

    # Convert stage annotations to numeric labels
    stage_mapping = {
        'W': 0,
        '1': 1,
        '2': 2,
        '3': 3,
        '4': 3,  # merge 3 and 4
        'R': 4
    }

    # Create full-length stage array
    stage_array = np.zeros(len(eeg)) - 1

    for i, sample in enumerate(st_ann.sample):
        if i < len(st_ann.sample) - 1:
            next_sample = st_ann.sample[i+1]
        else:
            next_sample = len(eeg)

        label = st_ann.symbol[i]
        if label in stage_mapping:
            stage_array[sample:next_sample] = stage_mapping[label]

    # -------------------------------------------------
    # Epoching
    # -------------------------------------------------

    samples_per_epoch = int(epoch_length * fs)
    n_epochs = len(eeg) // samples_per_epoch

    X_features = []
    y = []

    for i in range(n_epochs):
        start = i * samples_per_epoch
        end = start + samples_per_epoch

        epoch_signal = eeg[start:end]

        # skip if stage unknown
        stage = int(np.median(stage_array[start:end]))
        if stage < 0:
            continue

        epoch_signal = epoch_signal[np.newaxis, :]  # (1, time)

        bp = compute_bandpower_epoch(epoch_signal, fs)
        X_features.append(bp)
        y.append(stage)

    X_features = np.array(X_features)
    y = np.array(y)

    # Log transform
    X_features = np.log(X_features + 1e-6)

    return X_features, y
