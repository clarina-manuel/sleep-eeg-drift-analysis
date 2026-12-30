import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import classification_report, balanced_accuracy_score
from scipy.stats import spearmanr

# -------------------------------------------------
# Load data
# -------------------------------------------------

df = pd.read_csv("drift_feature_matrix.csv")

# -------------------------------------------------
# Create 5-level ordinal risk groups (quintiles)
# -------------------------------------------------

df["risk_level"] = pd.qcut(
    df["saii_score"],
    q=5,
    labels=[0, 1, 2, 3, 4]  # increasing risk
)

df["risk_level"] = df["risk_level"].astype(int)

print("Risk level distribution:")
print(df["risk_level"].value_counts().sort_index())

# -------------------------------------------------
# Features and labels
# -------------------------------------------------

X = df.drop(columns=["subject_id", "saii_score", "risk_level"])
y = df["risk_level"]

# -------------------------------------------------
# LOOCV (more appropriate for n=16)
# -------------------------------------------------

loo = LeaveOneOut()

y_true = []
y_pred = []

for train_index, test_index in loo.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    model = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.005, #0.05
        max_depth=16, #2
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    y_true.append(y_test.values[0])
    y_pred.append(pred[0])

# -------------------------------------------------
# Evaluation
# -------------------------------------------------

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))

# -------------------------------------------------
# Ordinal quality check: Spearman correlation
# -------------------------------------------------

rho, pval = spearmanr(y_true, y_pred)
print("Spearman correlation between true and predicted risk:")
print("rho =", rho)
print("p-value =", pval)

# -------------------------------------------------
# Feature importance (trained on full data for interpretability)
# -------------------------------------------------

model.fit(X, y)

importances = model.feature_importances_
sorted_idx = np.argsort(importances)

plt.figure()
plt.barh(X.columns[sorted_idx], importances[sorted_idx])
plt.xlabel("Feature Importance")
plt.title("Gradient Boosted Tree Importances (Ordinal Risk)")
plt.tight_layout()
plt.show()