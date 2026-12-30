import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wfdb
import yasa
import neurokit2 as nk
from scipy.stats import entropy
from collections import Counter

# ============================================================
# SETTINGS
# ============================================================

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_DIR = "/Users/clarina-manuel/Documents/sleep-research/mit-bih-polysomnographic-database-1.0.0"
SAVE_LATENT_DIR = "latent_outputs"
os.makedirs(SAVE_LATENT_DIR, exist_ok=True)

WINDOW_SEC = 30

# ============================================================
# ======================= ECG SECTION ========================
# ============================================================

def preprocess_ecg(ecg_signal, fs):
    cleaned = nk.ecg_clean(ecg_signal, sampling_rate=fs)
    signals, info = nk.ecg_process(cleaned, sampling_rate=fs)
    rpeaks = np.array(info["ECG_R_Peaks"])
    return rpeaks

def compute_saii(ecg_signal, fs):

    window_samples = fs * WINDOW_SEC
    rpeaks = preprocess_ecg(ecg_signal, fs)

    n_windows = len(ecg_signal) // window_samples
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
        pvc_burden = np.sum(rr < 0.8 * median_rr) / len(rr)
        rmssd = np.sqrt(np.mean(np.diff(rr)**2))

        hist, _ = np.histogram(rr, bins=10, density=True)
        rr_entropy = entropy(hist + 1e-6)
        max_rr_jump = np.max(np.abs(np.diff(rr)))

        rows.append([w, pvc_burden, rmssd, rr_entropy, max_rr_jump])

    df = pd.DataFrame(rows, columns=[
        "window","PVC","RMSSD","Entropy","MaxJump"
    ])

    if df.empty:
        return None

    # Z-score
    for col in ["PVC","RMSSD","Entropy","MaxJump"]:
        std = df[col].std()
        if std == 0:
            df[col+"_z"] = 0
        else:
            df[col+"_z"] = (df[col] - df[col].mean()) / std

    df["SAII"] = df[[c+"_z" for c in ["PVC","RMSSD","Entropy","MaxJump"]]].sum(axis=1)

    return df


# ============================================================
# ======================== VAE SECTION =======================
# ============================================================

class MLPVAE(nn.Module):
    def __init__(self, input_dim=6, latent_dim=4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(16, latent_dim)
        self.fc_logvar = nn.Linear(16, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


def train_vae(X_tensor, epochs=200):

    vae = MLPVAE(input_dim=6, latent_dim=4).to(DEVICE)
    optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)

    for epoch in range(epochs):
        optimizer.zero_grad()
        recon, mu, logvar = vae(X_tensor)
        recon_loss = F.mse_loss(recon, X_tensor)
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss = recon_loss + 0.1 * kld
        loss.backward()
        optimizer.step()

    return vae


def extract_latent(record_name):

    record = wfdb.rdrecord(os.path.join(DATA_DIR, record_name))
    annotation = wfdb.rdann(os.path.join(DATA_DIR, record_name), "st")

    preferred = ["EEG (C4-A1)", "EEG (O2-A1)"]
    eeg_index = None
    for name in preferred:
        if name in record.sig_name:
            eeg_index = record.sig_name.index(name)
            break
    # fallback to first EEG if preferred not found
    if eeg_index is None:
        eeg_channels = [ch for ch in record.sig_name if "EEG" in ch]
        if eeg_channels:
            eeg_index = record.sig_name.index(eeg_channels[0])
        else:
            raise ValueError(f"No EEG channel found for {record_name}")

    eeg = record.p_signal[:, eeg_index]
    print(f"Using EEG channel {record.sig_name[eeg_index]} for {record_name}")

    fs = record.fs

    samples_per_epoch = fs * WINDOW_SEC
    n_epochs = len(annotation.aux_note)

    band_names = ["Delta","Theta","Alpha","Sigma","Beta","Gamma"]
    band_features = []

    for i in range(n_epochs):
        start = i * samples_per_epoch
        end = start + samples_per_epoch
        segment = eeg[start:end]

        if len(segment) < samples_per_epoch:
            segment = np.pad(segment, (0, samples_per_epoch-len(segment)))

        bp = yasa.bandpower(segment.reshape(1,-1), sf=fs, relative=True)
        band_features.append([bp[name].values[0] for name in band_names])

    X = np.log(np.array(band_features) + 1e-8)
    X_tensor = torch.tensor(X, dtype=torch.float32).to(DEVICE)

    vae = train_vae(X_tensor)

    vae.eval()
    with torch.no_grad():
        _, mu, _ = vae(X_tensor)

    mu_np = mu.cpu().numpy()

    # SAVE LATENT
    np.savez(
        os.path.join(SAVE_LATENT_DIR, f"{record_name}_latent.npz"),
        latent_mu=mu_np
    )

    return mu_np


# ============================================================
# ================= NIGHT FEATURE PIPELINE ===================
# ============================================================

def extract_night_features(record_name):

    print("Processing:", record_name)

    record = wfdb.rdrecord(os.path.join(DATA_DIR, record_name))
    ecg = record.p_signal[:,0]
    fs = record.fs

    # SAII
    saii_df = compute_saii(ecg, fs)
    if saii_df is None:
        return None

    mean_saii = saii_df["SAII"].mean()
    pct_high_saii = np.mean(saii_df["SAII"] > 2)

    # LATENT + DRIFT
    mu_np = extract_latent(record_name)

    diffs = np.diff(mu_np, axis=0)
    drift = np.linalg.norm(diffs, axis=1)

    mean_drift = np.mean(drift)
    max_drift = np.max(drift)
    drift_std = np.std(drift)

    # Sleep staging
    annotation = wfdb.rdann(os.path.join(DATA_DIR, record_name), "st")
    stages = []

    for s in annotation.aux_note[:len(mu_np)]:
        label = s.strip()
        if "W" in label: stages.append(0)
        elif "1" in label: stages.append(1)
        elif "2" in label: stages.append(2)
        elif "3" in label or "4" in label: stages.append(3)
        elif "R" in label: stages.append(4)
        else: stages.append(np.nan)

    stages = np.array(stages)

    stage_N2_pct = np.mean(stages==2)
    stage_REM_pct = np.mean(stages==4)

    return {
        "record": record_name,
        "mean_drift": mean_drift,
        "max_drift": max_drift,
        "drift_std": drift_std,
        "mean_saii": mean_saii,
        "pct_high_saii": pct_high_saii,
        "stage_N2_pct": stage_N2_pct,
        "stage_REM_pct": stage_REM_pct
    }


# ============================================================
# ======================== RUN ALL ===========================
# ============================================================

records = [
    "slp01a","slp01b","slp02a","slp02b",
    "slp03","slp04","slp14","slp16",
    "slp32","slp37","slp41","slp45",
    "slp48","slp59","slp60","slp66"
]

rows = []

for r in records:
    feats = extract_night_features(r)
    if feats:
        rows.append(feats)

df = pd.DataFrame(rows)
df.to_csv("night_level_features.csv", index=False)

print(df.head())
print("Saved night_level_features.csv")