"""
Criterion 5 – Cross-Correlation Peak Analysis (Absolute Peak Version)

This script:
1. Loads window-based drift and SAII time series
2. Computes cross-correlation across lags
3. Identifies the absolute peak correlation (any direction)
4. Performs permutation testing per subject
5. Aggregates group-level significance
6. Tests directional bias among significant subjects
7. Visualizes lag distribution

Assumptions:
- One CSV per subject OR one combined CSV with subject column
- Columns:
    subject_id
    window_index (or time_index)
    mean_drift
    pct_high_saii
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, binomtest

# ==============================
# PARAMETERS
# ==============================

MAX_LAG = 10
N_PERM = 1000
ALPHA = 0.05

# ==============================
# HELPER FUNCTIONS
# ==============================

def compute_ccf(x, y, max_lag):
    """
    Compute cross-correlation across lag window.
    Returns lags and correlation values.
    """
    lags = range(-max_lag, max_lag + 1)
    corrs = []

    for lag in lags:
        if lag < 0:
            r, _ = pearsonr(x[:lag], y[-lag:])
        elif lag > 0:
            r, _ = pearsonr(x[lag:], y[:-lag])
        else:
            r, _ = pearsonr(x, y)
        corrs.append(r)

    return np.array(list(lags)), np.array(corrs)


def permutation_test(x, y, max_lag, n_perm=1000):
    """
    Compute empirical p-value for absolute peak correlation.
    """
    lags, corrs = compute_ccf(x, y, max_lag)
    obs_peak = np.max(np.abs(corrs))

    perm_peaks = []

    for _ in range(n_perm):
        y_perm = np.random.permutation(y)
        _, perm_corrs = compute_ccf(x, y_perm, max_lag)
        perm_peaks.append(np.max(np.abs(perm_corrs)))

    perm_peaks = np.array(perm_peaks)
    p_value = np.mean(perm_peaks >= obs_peak)

    peak_lag = lags[np.argmax(np.abs(corrs))]
    peak_r = corrs[np.argmax(np.abs(corrs))]

    return peak_lag, peak_r, obs_peak, p_value


# ==============================
# LOAD DATA
# ==============================

df = pd.read_csv("src/window-based/ecg/lag_analysis/saii_drift_all_subjects.csv")

subjects = df["subject_id"].unique()

results = []

print("\n===== Subject-Level Results =====\n")

for sub in subjects:
    sub_df = df[df["subject_id"] == sub].sort_values("window")

    x = sub_df["Drift"].values
    y = sub_df["SAII"].values

    if len(x) < (MAX_LAG * 2 + 1):
        print(f"{sub} skipped (not enough windows)")
        continue

    peak_lag, peak_r, obs_peak, p_value = permutation_test(
        x, y, MAX_LAG, N_PERM
    )

    sig = p_value < ALPHA

    print(
        f"{sub} | peak lag={peak_lag} | r={peak_r:.3f} | "
        f"|r|={obs_peak:.3f} | p={p_value:.4f}"
    )

    results.append(
        {
            "subject": sub,
            "peak_lag": peak_lag,
            "peak_r": peak_r,
            "abs_peak_r": obs_peak,
            "p_value": p_value,
            "significant": sig,
        }
    )

results_df = pd.DataFrame(results)

# ==============================
# GROUP-LEVEL ANALYSIS
# ==============================

print("\n===== Group-Level Summary =====\n")

n_total = len(results_df)
n_sig = results_df["significant"].sum()

print(f"Significant coupling (any direction): {n_sig}/{n_total}")

# Binomial test: is proportion > chance?
binom_any = binomtest(n_sig, n_total, p=0.05, alternative="greater")
print(f"Binomial test (any direction): p = {binom_any.pvalue:.5f}")

# Directional bias (only among significant subjects)
sig_df = results_df[results_df["significant"]]

if len(sig_df) > 0:
    n_pos = (sig_df["peak_lag"] > 0).sum()
    n_neg = (sig_df["peak_lag"] < 0).sum()

    print("\nDirectional breakdown (significant only):")
    print(f"Positive lags (drift → SAII): {n_pos}")
    print(f"Negative lags (SAII → drift): {n_neg}")

    # Test directional bias (is positive > 50%?)
    dir_test = binomtest(n_pos, len(sig_df), p=0.5)
    print(f"Directional bias test p = {dir_test.pvalue:.5f}")

    median_lag = sig_df["peak_lag"].median()
    print(f"Median significant lag: {median_lag}")

else:
    print("No significant subjects found.")

# ==============================
# VISUALIZATION
# ==============================

plt.figure()
plt.hist(results_df["peak_lag"], bins=2*MAX_LAG+1)
plt.axvline(0)
plt.title("Distribution of Peak Lags Across Subjects")
plt.xlabel("Lag (windows)")
plt.ylabel("Number of Subjects")
plt.show()

print("\nAnalysis complete.\n")