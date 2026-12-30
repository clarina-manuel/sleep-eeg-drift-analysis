import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, binomtest
from tqdm import tqdm

# ================================
# SETTINGS
# ================================

DATA_DIR = "src/window-based/ecg/lag_analysis"   # <-- CHANGE THIS
FORWARD_LAGS = [1, 2, 3]
N_PERM = 1000
ALPHA = 0.05

# ================================
# FUNCTION: forward lag correlation
# ================================

def forward_lag_corr(drift, saii, lag):
    """
    Computes correlation between drift(t) and saii(t+lag)
    """
    if lag >= len(drift):
        return np.nan
    
    x = drift[:-lag]
    y = saii[lag:]
    
    if len(x) < 3:
        return np.nan
    
    return pearsonr(x, y)[0]

# ================================
# SUBJECT LOOP
# ================================

results = []

for file in os.listdir(DATA_DIR):
    if not file.endswith(".csv"):
        continue
    
    subject = file.replace(".csv", "")
    df = pd.read_csv(os.path.join(DATA_DIR, file))
    
    # Ensure correct columns
    if not {"Drift", "SAII"}.issubset(df.columns):
        print(f"Skipping {subject}: missing columns")
        continue
    
    drift = df["Drift"].values
    saii = df["SAII"].values
    
    # Z-score
    drift = (drift - np.mean(drift)) / np.std(drift)
    saii = (saii - np.mean(saii)) / np.std(saii)
    
    # Compute forward correlations
    forward_rs = []
    for lag in FORWARD_LAGS:
        r = forward_lag_corr(drift, saii, lag)
        forward_rs.append(r)
    
    forward_rs = np.array(forward_rs)
    
    # Take strongest positive-lag effect
    best_idx = np.nanargmax(forward_rs)
    best_lag = FORWARD_LAGS[best_idx]
    best_r = forward_rs[best_idx]
    
    # Permutation test
    perm_rs = []
    
    for _ in range(N_PERM):
        shuffled = np.random.permutation(saii)
        perm_vals = []
        for lag in FORWARD_LAGS:
            r_perm = forward_lag_corr(drift, shuffled, lag)
            perm_vals.append(r_perm)
        perm_rs.append(np.nanmax(perm_vals))
    
    perm_rs = np.array(perm_rs)
    
    p_val = np.mean(perm_rs >= best_r)
    
    results.append({
        "subject": subject,
        "best_forward_lag": best_lag,
        "r": best_r,
        "p": p_val
    })
    
    print(f"{subject} | best lag=+{best_lag} | r={best_r:.3f} | p={p_val:.4f}")

# ================================
# GROUP ANALYSIS
# ================================

results_df = pd.DataFrame(results)

sig_count = np.sum(results_df["p"] < ALPHA)
total = len(results_df)

print("\n===== GROUP SUMMARY =====")
print(f"Significant forward predictors: {sig_count}/{total}")

binom_p = binomtest(sig_count, total, ALPHA, alternative="greater").pvalue
print(f"Binomial test p-value: {binom_p:.5f}")

results_df.to_csv("forward_lag_results.csv", index=False)

print("\nResults saved to forward_lag_results.csv")
print("Analysis complete.")