from scipy.stats import pearsonr
import pandas as pd

df = pd.read_csv("night_level_features.csv")
print(df[['mean_drift', 'max_drift', 'drift_std']].corr())

r, p = pearsonr(df['mean_drift'], df['pct_high_saii'])

print("Pearson r:", r)
print("p-value:", p)

from sklearn.preprocessing import StandardScaler

risk_vars = df[['pct_high_saii']]  # add ahi, pvc_burden later
scaler = StandardScaler()
risk_z = scaler.fit_transform(risk_vars)

df['ecg_risk_score'] = risk_z.mean(axis=1)