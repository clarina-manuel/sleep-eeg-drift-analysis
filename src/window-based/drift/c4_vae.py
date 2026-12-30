# src/window-based/drift/c3_vae.py
import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

# -------------------------------
# CONFIG
# -------------------------------
DATA_DIR = "mit-bih-polysomnographic-database-1.0.0"
BATCH_SIZE = 16
EPOCHS = 1000
LATENT_DIM = 4
LR = 1e-3
hidden_dim = 256
kl_weight = 0.005  # weight for KL divergence in loss

import random
import numpy as np
import torch

SEED = 67
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# -------------------------------
# 1️⃣ LOAD AND PREPROCESS DATA
# -------------------------------
st_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".st-")]
print(f"Found {len(st_files)} .st- files")

# Determine target length (shortest file)
lengths = []
for f in st_files:
    arr = np.fromfile(os.path.join(DATA_DIR, f), dtype=np.int16)
    lengths.append(len(arr))
target_len = min(lengths)
print(f"Target length for all files: {target_len}")

# Load, truncate/pad, normalize
all_data = []
for f in st_files:
    arr = np.fromfile(os.path.join(DATA_DIR, f), dtype=np.int16).astype(np.float32)
    if len(arr) > target_len:
        arr = arr[:target_len]
    elif len(arr) < target_len:
        arr = np.pad(arr, (0, target_len - len(arr)), mode='constant')
    # Normalize per subject
    arr = (arr - arr.mean()) / (arr.std() + 1e-8)
    all_data.append(arr)

all_data = np.stack(all_data)  # shape = (n_subjects, target_len)
print(f"Stacked data shape: {all_data.shape}")

data_tensor = torch.from_numpy(all_data).float()

# -------------------------------
# 2️⃣ TRAIN/VALIDATION SPLIT
# -------------------------------
n_subjects = data_tensor.shape[0]
val_size = max(1, int(0.2 * n_subjects))
train_size = n_subjects - val_size
train_dataset, val_dataset = random_split(data_tensor, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

print(f"Training on {train_size} subjects, validating on {val_size} subjects")

# -------------------------------
# 3️⃣ VAE MODEL
# -------------------------------
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim//4),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim//4, latent_dim)
        self.logvar = nn.Linear(hidden_dim//4, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim//4),
            nn.ReLU(),
            nn.Linear(hidden_dim//4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

# -------------------------------
# 4️⃣ LOSS FUNCTION
# -------------------------------
def vae_loss(recon, x, mu, logvar, kl_weight=1.0):
    recon_loss = nn.MSELoss()(recon, x)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_weight * kl_loss, recon_loss.item()

# -------------------------------
# 5️⃣ TRAINING
# -------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = VAE(input_dim=target_len, latent_dim=LATENT_DIM, hidden_dim=hidden_dim).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        recon, mu, logvar = model(batch)
        loss, recon_loss = vae_loss(recon, batch, mu, logvar, kl_weight)
        loss.backward()
        optimizer.step()
        train_loss += recon_loss * batch.size(0)
    train_loss /= train_size
    print(f"Epoch {epoch}/{EPOCHS} - Train RMSE: {train_loss**0.5:.4f}")

# -------------------------------
# 6️⃣ VALIDATION RMSE PER SUBJECT
# -------------------------------
model.eval()
val_rmse = []
with torch.no_grad():
    for idx, batch in enumerate(val_dataset):
        batch = batch.unsqueeze(0).to(device)
        recon, _, _ = model(batch)
        rmse = torch.sqrt(nn.MSELoss()(recon, batch))
        val_rmse.append(rmse.item())
        print(f"Subject {idx} RMSE: {rmse.item():.4f}")

overall_rmse = np.mean(val_rmse)
print(f"\nOverall validation RMSE: {overall_rmse:.4f}")