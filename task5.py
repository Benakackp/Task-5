import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Setup artifacts folder
ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# 2. Load dataset
data = pd.read_csv("heart.csv")  # make sure heart.csv is in the same folder

X = data.drop("target", axis=1)
y = data["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

# Save classification report
report_dt = classification_report(y_test, y_pred_dt)
with open(os.path.join(ARTIFACTS_DIR, "decision_tree_report.txt"), "w") as f:
    f.write("Decision Tree Report\n")
    f.write(report_dt)
    f.write(f"\nAccuracy: {accuracy_score(y_test, y_pred_dt):.4f}")

# Save confusion matrix
cm_dt = confusion_matrix(y_test, y_pred_dt)
plt.figure(figsize=(6,5))
sns.heatmap(cm_dt, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Decision Tree")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(ARTIFACTS_DIR, "decision_tree_confusion_matrix.png"))
plt.close()

# Save decision tree visualization
plt.figure(figsize=(20,10))
plot_tree(dt, feature_names=X.columns, class_names=["No Disease", "Disease"], filled=True)
plt.savefig(os.path.join(ARTIFACTS_DIR, "decision_tree.png"))
plt.close()

# 4. Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

# Save classification report
report_rf = classification_report(y_test, y_pred_rf)
with open(os.path.join(ARTIFACTS_DIR, "random_forest_report.txt"), "w") as f:
    f.write("Random Forest Report\n")
    f.write(report_rf)
    f.write(f"\nAccuracy: {accuracy_score(y_test, y_pred_rf):.4f}")

# Save confusion matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(6,5))
sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Greens")
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(ARTIFACTS_DIR, "random_forest_confusion_matrix.png"))
plt.close()

# Save feature importance
importances = rf.feature_importances_
feat_importances = pd.Series(importances, index=X.columns)
plt.figure(figsize=(10,6))
feat_importances.sort_values().plot(kind="barh")
plt.title("Feature Importance (Random Forest)")
plt.savefig(os.path.join(ARTIFACTS_DIR, "random_forest_feature_importance.png"))
plt.close()

# 5. Cross-validation
cv_scores_dt = cross_val_score(dt, X, y, cv=5)
cv_scores_rf = cross_val_score(rf, X, y, cv=5)

with open(os.path.join(ARTIFACTS_DIR, "cross_validation_results.txt"), "w") as f:
    f.write("Cross-Validation Results\n")
    f.write(f"Decision Tree (mean acc): {cv_scores_dt.mean():.4f}\n")
    f.write(f"Random Forest (mean acc): {cv_scores_rf.mean():.4f}\n")

print(f"✅ All artifacts saved inside: {ARTIFACTS_DIR}")