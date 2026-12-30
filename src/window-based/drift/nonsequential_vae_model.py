import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import wfdb
import yasa

# -----------------------------
# SETTINGS
# -----------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

RECORD_NAME = "slp01a"
DATA_DIR = "data/correct"
SAVE_DIR = "src/drift/vae_outputs"
os.makedirs(SAVE_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# LOAD EEG + BANDPOWER FEATURES
# -----------------------------
record_path = os.path.join(DATA_DIR, RECORD_NAME)
record = wfdb.rdrecord(record_path)
annotation = wfdb.rdann(record_path, "st-")

signals = record.p_signal
fs = record.fs
channels = record.sig_name

eeg_index = channels.index("EEG (C4-A1)")
eeg = signals[:, eeg_index]

# -----------------------------
# Compute YASA time-resolved bandpower per epoch
# -----------------------------
epoch_len = 30
samples_per_epoch = int(epoch_len * fs)
num_epochs = len(annotation.aux_note)

band_names = ["Delta", "Theta", "Alpha", "Sigma", "Beta", "Gamma"]
band_features = []

for i in range(num_epochs):
    start = i * samples_per_epoch
    end = start + samples_per_epoch
    segment = eeg[start:end]

    # Pad if needed
    if len(segment) < samples_per_epoch:
        segment = np.pad(segment, (0, samples_per_epoch - len(segment)), mode="edge")
    
    segment_2d = segment.reshape(1, -1)
    bp = yasa.bandpower(segment_2d, sf=fs, relative=True)
    band_features.append([bp[name].values[0] for name in band_names])

X = np.log(np.array(band_features) + 1e-8)  # log-transform like before
X = torch.tensor(X, dtype=torch.float32).to(DEVICE)

print("Feature matrix shape (epochs x bands):", X.shape)

# -----------------------------
# NON-SEQUENTIAL VAE
# -----------------------------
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

def loss_fn(recon, x, mu, logvar, beta=0.1):
    recon_loss = F.mse_loss(recon, x, reduction="mean")
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kld, recon_loss, kld

# -----------------------------
# TRAIN
# -----------------------------
vae = MLPVAE(input_dim=X.shape[1], latent_dim=4).to(DEVICE)
optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
loader = torch.utils.data.DataLoader(X, batch_size=16, shuffle=True)

loss_history = []
n_epochs = 200

for epoch in range(n_epochs):
    total_loss = 0
    for batch in loader:
        optimizer.zero_grad()
        recon, mu, logvar = vae(batch)
        loss, _, _ = loss_fn(recon, batch, mu, logvar)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.size(0)
    epoch_loss = total_loss / len(X)
    loss_history.append(epoch_loss)
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}/{n_epochs}, Loss: {epoch_loss:.4f}")

# -----------------------------
# EVALUATE LATENT SPACE
# -----------------------------
vae.eval()
with torch.no_grad():
    recon, mu, _ = vae(X)

mse = F.mse_loss(recon, X).item()
print("Reconstruction MSE:", mse)

# PCA for latent space
mu_np = mu.cpu().numpy()
pca = PCA()
pca.fit(mu_np)
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("PCA Explained Variance Ratio:", explained_variance)
print("Cumulative Variance:", cumulative_variance)

# -----------------------------
# LATENT TRAJECTORY PLOT
# -----------------------------
plt.figure(figsize=(10,5))
for i in range(mu_np.shape[1]):
    plt.plot(mu_np[:, i], label=f"Latent Dim {i+1}", alpha=0.7)
plt.xlabel("Epoch")
plt.ylabel("Latent Value")
plt.title("Non-Sequential VAE Latent Trajectories")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "latent_trajectories.png"))
plt.show()

# -----------------------------
# Reconstruction Quality Plot
# -----------------------------
X_np = X.cpu().numpy()
recon_np = recon.cpu().numpy()

plt.figure(figsize=(5,5))
plt.scatter(X_np.flatten(), recon_np.flatten(), s=8, alpha=0.4)
plt.xlabel("Original Features")
plt.ylabel("Reconstructed Features")
plt.title("Reconstruction Quality")
plt.plot(
    [X_np.min(), X_np.max()],
    [X_np.min(), X_np.max()],
    linestyle="--"
)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "reconstruction_scatter.png"), dpi=300)
plt.close()

# -----------------------------
# PCA Explained Variance Plot
# -----------------------------
plt.figure(figsize=(6,4))
plt.bar(range(1, len(explained_variance)+1), explained_variance)
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("PCA Explained Variance (Latent Space)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "latent_pca_variance.png"), dpi=300)
plt.close()

# -----------------------------
# PCA Cumulative Variance Plot
# -----------------------------
plt.figure(figsize=(6,4))
plt.plot(cumulative_variance, marker="o")
plt.axhline(0.95, linestyle="--")
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative PCA Variance")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "latent_pca_cumulative.png"), dpi=300)
plt.close()

# -----------------------------
# Latent Trajectory Plot
# -----------------------------
def smooth(x, window=5):
    return np.convolve(x, np.ones(window)/window, mode='same')

plt.figure(figsize=(10,5))
for i in range(mu_np.shape[1]):
    plt.plot(smooth(mu_np[:, i]), label=f"Latent Dim {i+1}", alpha=0.8)

plt.xlabel("Epoch")
plt.ylabel("Latent Value")
plt.title("Latent Trajectories Over Time")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "latent_trajectory.png"), dpi=300)
plt.close()

# -----------------------------
# HYPNOGRAM + LATENT OVERLAY
# -----------------------------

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

# Smooth latent trajectories (same as before)
latent_smooth = np.array([smooth(mu_np[:, i]) for i in range(mu_np.shape[1])])

# Scale latent dims to match hypnogram vertical range
latent_scaled = []
for i in range(latent_smooth.shape[0]):
    x = latent_smooth[i]
    x_norm = (x - x.min()) / (x.max() - x.min())
    x_scaled = x_norm * 4  # match hypnogram range 0–4
    latent_scaled.append(x_scaled)

latent_scaled = np.array(latent_scaled)

# Plot
plt.figure(figsize=(12,6))

# Hypnogram
plt.step(range(len(stages)), stages, where="mid", linewidth=2, label="Sleep Stage")

# Overlay latent dims
for i in range(latent_scaled.shape[0]):
    plt.plot(latent_scaled[i], alpha=0.6, label=f"Latent {i+1}")

plt.gca().invert_yaxis()
plt.yticks([0,1,2,3,4], ["W", "N1", "N2", "N3", "REM"])
plt.xlabel("Epoch")
plt.ylabel("Sleep Stage")
plt.title("Latent Trajectories Overlaid on Hypnogram")
plt.legend(loc="upper right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "latent_overlay_hypnogram.png"), dpi=300)
plt.show()

# -----------------------------
# SAVE OUTPUTS
# -----------------------------
np.savez(
    os.path.join(SAVE_DIR, "vae_outputs.npz"),
    latent_mu=mu_np,
    X=X.cpu().numpy(),
    recon=recon.cpu().numpy(),
    explained_variance=explained_variance,
    cumulative_variance=cumulative_variance
)

print("Saved VAE outputs to:", SAVE_DIR)
