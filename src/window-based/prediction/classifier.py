import pandas as pd
import numpy as np

df = pd.read_csv("drift_feature_matrix.csv")

#-------------thresholds
threshold = df["saii_score"].quantile(0.75)

print("Upper quartile SAII threshold:", threshold)

# Create binary label
df["high_risk"] = (df["saii_score"] >= threshold).astype(int)

print(df["high_risk"].value_counts())


#-------------classifier
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Separate features and labels
X = df.drop(columns=["subject_id", "saii_score", "high_risk"])
y = df["high_risk"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Initialize model
model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# Evaluate
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))



#-------------feature importance
import matplotlib.pyplot as plt

importances = model.feature_importances_
feature_names = X.columns

sorted_idx = np.argsort(importances)

plt.figure()
plt.barh(feature_names[sorted_idx], importances[sorted_idx])
plt.xlabel("Feature Importance")
plt.title("Gradient Boosted Tree Importances")
plt.tight_layout()
plt.show()



#-------------leave one out cross validation
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score
import numpy as np

loo = LeaveOneOut()

y_true = []
y_scores = []

for train_index, test_index in loo.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    )

    model.fit(X_train, y_train)

    prob = model.predict_proba(X_test)[:, 1]

    y_true.append(y_test.values[0])
    y_scores.append(prob[0])

# Now compute AUC once across all predictions
auc = roc_auc_score(y_true, y_scores)
print("LOOCV ROC-AUC:", auc)