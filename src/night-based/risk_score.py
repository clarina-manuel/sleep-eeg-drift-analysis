import pandas as pd

drift_df = pd.read_csv("night_level_features.csv")
ecg_df = pd.read_csv("ecg_night_metrics.csv")

df = drift_df.merge(ecg_df, on="record")

print(df.head())

from sklearn.preprocessing import StandardScaler

risk_vars = df[['mean_pvc', 'mean_rmssd', 'mean_entropy', 'mean_maxjump']]

scaler = StandardScaler()
risk_z = scaler.fit_transform(risk_vars)

df['ecg_risk_score'] = risk_z.mean(axis=1)

from scipy.stats import pearsonr

r, p = pearsonr(df['mean_drift'], df['ecg_risk_score'])

df.to_csv("merged_night_metrics.csv", index=False)

print("Pearson r:", r)
print("p-value:", p)