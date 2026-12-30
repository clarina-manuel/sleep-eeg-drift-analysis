'''
# src/window-based/ecg/correlation_drift_ecg.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# -------------------------------
# CONFIG
# -------------------------------
CSV_FILE = "src/window-based/ecg/saii_drift_all_subjects.csv"  # CSV with columns: 'subject', 'mean_drift', 'ecg_risk'
N_PERMUTATIONS = 10000
SEED = 123 #42

np.random.seed(SEED)

# -------------------------------
# 1️⃣ LOAD DATA
# -------------------------------
df = pd.read_csv(CSV_FILE)
print(f"Loaded {len(df)} subjects")
print(df.head())

# -------------------------------
# 2️⃣ SCATTER PLOT
# -------------------------------
plt.figure(figsize=(6, 4))
plt.scatter(df['Drift'], df['SAII'], color='blue')
plt.xlabel('Mean Latent Drift')
plt.ylabel('ECG Risk Score')
plt.title('Mean Latent Drift vs ECG Risk')
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 3️⃣ OBSERVED PEARSON CORRELATION
# -------------------------------
r_obs, p_obs = pearsonr(df['Drift'], df['SAII'])
print(f"Observed Pearson r = {r_obs:.3f}, p = {p_obs:.4f}")

from scipy.stats import spearmanr

rho, p_spearman = spearmanr(df['Drift'], df['SAII'])
print(f"Spearman rho = {rho:.3f}, p = {p_spearman:.4f}")

# -------------------------------
# 4️⃣ PERMUTATION TEST
# -------------------------------
permuted_rs = []
for i in range(N_PERMUTATIONS):
    permuted_r, _ = pearsonr(df['Drift'], np.random.permutation(df['SAII']))
    permuted_rs.append(permuted_r)

permuted_rs = np.array(permuted_rs)

# Two-sided p-value
p_perm = np.mean(np.abs(permuted_rs) >= np.abs(r_obs))
print(f"Permutation test p-value = {p_perm:.4f}")

# -------------------------------
# 5️⃣ CRITERION CHECK
# -------------------------------
if p_perm < 0.05 and r_obs >= 0.30:
    print("✅ Criterion met: statistically significant correlation and r >= 0.30")
else:
    print("❌ Criterion NOT met: correlation does not meet significance or r threshold")

'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr, kendalltau
from sklearn.feature_selection import mutual_info_regression
from statsmodels.nonparametric.smoothers_lowess import lowess

# ==============================
# Load Data
# ==============================
df = pd.read_csv("src/window-based/ecg/saii_drift_all_subjects.csv")  # change filename if needed

x = df['Drift'].values
y = df['SAII'].values

# ==============================
# 1. Pearson
# ==============================
r_pearson, p_pearson = pearsonr(x, y)
print(f"Pearson r = {r_pearson:.3f}, p = {p_pearson:.5f}")

# ==============================
# 2. Spearman
# ==============================
rho_spearman, p_spearman = spearmanr(x, y)
print(f"Spearman rho = {rho_spearman:.3f}, p = {p_spearman:.5f}")

# ==============================
# 3. Kendall
# ==============================
tau_kendall, p_kendall = kendalltau(x, y)
print(f"Kendall tau = {tau_kendall:.3f}, p = {p_kendall:.5f}")

# ==============================
# 4. Distance Correlation
# ==============================

def distance_corr(x, y):
    x = x[:, None]
    y = y[:, None]
    
    a = np.sqrt(((x - x.T) ** 2))
    b = np.sqrt(((y - y.T) ** 2))
    
    A = a - a.mean(axis=0)[None, :] - a.mean(axis=1)[:, None] + a.mean()
    B = b - b.mean(axis=0)[None, :] - b.mean(axis=1)[:, None] + b.mean()
    
    dcov = np.sqrt((A * B).mean())
    dvar_x = np.sqrt((A * A).mean())
    dvar_y = np.sqrt((B * B).mean())
    
    return dcov / np.sqrt(dvar_x * dvar_y)

dcor_observed = distance_corr(x, y)

# Permutation test
n_perm = 100
perm_stats = []

for _ in range(n_perm):
    y_perm = np.random.permutation(y)
    perm_stats.append(distance_corr(x, y_perm))

perm_stats = np.array(perm_stats)
p_dcor = np.mean(perm_stats >= dcor_observed)

print(f"Distance correlation = {dcor_observed:.3f}")
print(f"Distance correlation permutation p = {p_dcor:.5f}")



# ==============================
# 5. Mutual Information
# ==============================
mi_observed = mutual_info_regression(x.reshape(-1,1), y, random_state=42)[0]

perm_mi = []
for _ in range(10000):
    y_perm = np.random.permutation(y)
    mi_perm = mutual_info_regression(x.reshape(-1,1), y_perm, random_state=42)[0]
    perm_mi.append(mi_perm)

perm_mi = np.array(perm_mi)
p_mi = np.mean(perm_mi >= mi_observed)

print(f"Mutual Information = {mi_observed:.4f}")
print(f"Mutual Information permutation p = {p_mi:.5f}")



# ==============================
# 6. Scatter Plot + LOESS
# ==============================
plt.figure()
plt.scatter(x, y, alpha=0.7)

# LOESS smoothing
loess_result = lowess(y, x, frac=0.5)
plt.plot(loess_result[:, 0], loess_result[:, 1])

plt.xlabel("Mean Latent Drift")
plt.ylabel("ECG Risk Score")
plt.title("Latent Drift vs ECG Risk")
plt.show()