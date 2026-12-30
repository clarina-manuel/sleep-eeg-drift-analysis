import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

# ------------------ Load data ------------------
df = pd.read_csv("drift_feature_matrix.csv")

# List all drift features
all_features = [
    "mean_step","std_step","max_step","p90_step",
    "path_length",
    "mean_var","max_var","sum_var",
    "mean_dist_centroid","std_dist_centroid","max_dist_centroid",
    "mean_accel","max_accel","std_accel",
    "mean_autocorr","min_autocorr","mean_hf_power"
]

# ------------------ Feature selection ------------------
# Compute Spearman correlation with SAII
feature_corrs = {}
for f in all_features:
    rho, _ = spearmanr(df[f], df["saii_score"])
    feature_corrs[f] = abs(rho)  # take absolute for strength

# Pick top N features (you can tune N)
top_n = 10
top_features = sorted(feature_corrs, key=feature_corrs.get, reverse=True)[:top_n]
print("Top features based on Spearman correlation with SAII:", top_features)

X = df[top_features]
y = df["saii_score"]

# Standardize features for Ridge
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------ LOOCV evaluation ------------------
loo = LeaveOneOut()

def loo_regression(model, X_data, y_data):
    y_true, y_pred = [], []
    for train_index, test_index in loo.split(X_data):
        X_train, X_test = X_data[train_index], X_data[test_index]
        y_train, y_test = y_data[train_index], y_data[test_index]

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        y_true.append(y_test.values[0])
        y_pred.append(pred[0])
    return np.array(y_true), np.array(y_pred)

# ------------------ Ridge Regression ------------------
ridge_model = Ridge(alpha=1.0) #1.0
y_true_ridge, y_pred_ridge = loo_regression(ridge_model, X_scaled, y)

rho_ridge, pval_ridge = spearmanr(y_true_ridge, y_pred_ridge)
rmse_ridge = np.sqrt(mean_squared_error(y_true_ridge, y_pred_ridge))

print("\nRidge Regression Results:")
print(f"Spearman correlation: {rho_ridge:.3f}, p-value: {pval_ridge:.4f}")
print(f"RMSE: {rmse_ridge:.3f}")

# ------------------ Gradient Boosted Regression ------------------
gbr_model = GradientBoostingRegressor(
    n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42
)
y_true_gbr, y_pred_gbr = loo_regression(gbr_model, X.values, y)

rho_gbr, pval_gbr = spearmanr(y_true_gbr, y_pred_gbr)
rmse_gbr = np.sqrt(mean_squared_error(y_true_gbr, y_pred_gbr))

print("\nGradient Boosted Regression Results:")
print(f"Spearman correlation: {rho_gbr:.3f}, p-value: {pval_gbr:.4f}")
print(f"RMSE: {rmse_gbr:.3f}")

# ------------------ Plotting ------------------
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.scatter(y_true_ridge, y_pred_ridge, color='blue')
plt.plot([min(y), max(y)], [min(y), max(y)], 'k--')
plt.xlabel("True SAII")
plt.ylabel("Predicted SAII")
plt.title("Ridge Regression")

plt.subplot(1,2,2)
plt.scatter(y_true_gbr, y_pred_gbr, color='green')
plt.plot([min(y), max(y)], [min(y), max(y)], 'k--')
plt.xlabel("True SAII")
plt.ylabel("Predicted SAII")
plt.title("Gradient Boosted Regression")

plt.tight_layout()
plt.show()

import shap

# ------------------ SHAP analysis ------------------
ridge_model.fit(X_scaled, y)  # make sure model is fitted

# Create SHAP explainer
explainer = shap.LinearExplainer(ridge_model, X_scaled, feature_perturbation="interventional")
shap_values = explainer.shap_values(X_scaled)  # shape: n_samples x n_features

# Compute average absolute SHAP per feature
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

# Percentage contribution
percent_contrib = 100 * mean_abs_shap / mean_abs_shap.sum()
shap_summary = pd.DataFrame({
    "feature": top_features,
    "percent_contribution": percent_contrib
}).sort_values("percent_contribution", ascending=False)

print("\nSHAP Feature Contributions (>10% threshold):")
print(shap_summary[shap_summary["percent_contribution"] > 10])

# ------------------ Plot SHAP percent contributions ------------------
plt.figure(figsize=(10,6))
plt.barh(shap_summary["feature"], shap_summary["percent_contribution"], color='skyblue')
plt.xlabel("Percent Contribution to Ridge Model Output")
plt.title("Feature Importance (SHAP) - Ridge Regression")
plt.gca().invert_yaxis()  # highest on top
plt.tight_layout()
plt.show()


# ==========================================================
# ------------------ ABLATION ANALYSIS ---------------------
# ==========================================================

def evaluate_model(model, X_data, y_data, scale=False):
    if scale:
        scaler = StandardScaler()
        X_data = scaler.fit_transform(X_data)
    y_true, y_pred = loo_regression(model, X_data, y_data)
    rho, pval = spearmanr(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return rho, pval, rmse


print("\n================ FULL MODEL PERFORMANCE ================")

# Full model (already using top_features)
rho_full_ridge, p_full_ridge, rmse_full_ridge = evaluate_model(
    Ridge(alpha=1.0), X[top_features], y, scale=True
)

print(f"Full Ridge → ρ={rho_full_ridge:.3f}, p={p_full_ridge:.4f}, RMSE={rmse_full_ridge:.3f}")


# ----------------------------------------------------------
# Remove ONE key drift metric (example: max_accel)
# ----------------------------------------------------------

feature_to_remove = "max_accel"

if feature_to_remove in top_features:
    reduced_features = [f for f in top_features if f != feature_to_remove]
else:
    reduced_features = top_features.copy()

print(f"\nRemoving feature: {feature_to_remove}")

rho_reduced_ridge, p_reduced_ridge, rmse_reduced_ridge = evaluate_model(
    Ridge(alpha=1.0), X[reduced_features], y, scale=True
)

print(f"Reduced Ridge → ρ={rho_reduced_ridge:.3f}, p={p_reduced_ridge:.4f}, RMSE={rmse_reduced_ridge:.3f}")

print("\nPerformance Change After Removal:")
print(f"Δ Spearman ρ: {rho_reduced_ridge - rho_full_ridge:.3f}")
print(f"Δ RMSE: {rmse_reduced_ridge - rmse_full_ridge:.3f}")


# ----------------------------------------------------------
# Compare Against Single EEG Band Power Feature
# ----------------------------------------------------------

print("\n================ EEG BAND POWER ONLY =================")

single_feature = ["mean_hf_power"]

rho_single_ridge, p_single_ridge, rmse_single_ridge = evaluate_model(
    Ridge(alpha=1.0), df[single_feature], y, scale=True
)

print(f"HF Power Only → ρ={rho_single_ridge:.3f}, p={p_single_ridge:.4f}, RMSE={rmse_single_ridge:.3f}")


# ----------------------------------------------------------
# Optional: Compare Gradient Boosted Model Too
# ----------------------------------------------------------

print("\n=========== Gradient Boosted Comparison ===========")

rho_full_gbr, p_full_gbr, rmse_full_gbr = evaluate_model(
    GradientBoostingRegressor(
        n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42
    ),
    X[top_features],
    y,
    scale=False
)

print(f"Full GBR → ρ={rho_full_gbr:.3f}, p={p_full_gbr:.4f}, RMSE={rmse_full_gbr:.3f}")

rho_single_gbr, p_single_gbr, rmse_single_gbr = evaluate_model(
    GradientBoostingRegressor(
        n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42
    ),
    df[single_feature],
    y,
    scale=False
)

print(f"HF Power Only GBR → ρ={rho_single_gbr:.3f}, p={p_single_gbr:.4f}, RMSE={rmse_single_gbr:.3f}")