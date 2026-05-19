import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc

# Create output folder
os.makedirs("output", exist_ok=True)

# Load dataset
data = pd.read_csv("data/student_data.csv")

print("\nDataset Preview:\n", data.head())

# Encode target (pass/fail → 1/0)
le = LabelEncoder()
data['result'] = le.fit_transform(data['result'])

# Features & target
X = data[['hours_studied', 'sleep_hours', 'attendance']]
y = data['result']

# ==============================
# 🔥 CROSS VALIDATION (IMPORTANT)
# ==============================
models = {
    "Logistic_Regression": LogisticRegression(max_iter=1000),
    "Decision_Tree": DecisionTreeClassifier(),
    "Random_Forest": RandomForestClassifier()
}

print("\n=== CROSS VALIDATION RESULTS ===")
cv_results = {}

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)
    cv_results[name] = scores.mean()
    print(f"{name}: {scores.mean():.2f}")

# ==============================
# TRAIN TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

results = {}

# ==============================
# TRAINING & EVALUATION
# ==============================
for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.2f}")

    # --------------------------
    # Confusion Matrix
    # --------------------------
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"output/{name}_confusion_matrix.png")
    plt.close()

    # --------------------------
    # ROC Curve
    # --------------------------
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
        plt.plot([0, 1], [0, 1], linestyle='--')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{name} ROC Curve")
        plt.legend()
        plt.savefig(f"output/{name}_roc_curve.png")
        plt.close()

# ==============================
# MODEL COMPARISON GRAPH
# ==============================
plt.figure()
plt.bar(results.keys(), results.values())
plt.title("Model Accuracy Comparison (Test Data)")
plt.ylabel("Accuracy")
plt.savefig("output/model_comparison_test.png")
plt.close()

plt.figure()
plt.bar(cv_results.keys(), cv_results.values())
plt.title("Model Accuracy Comparison (Cross Validation)")
plt.ylabel("Accuracy")
plt.savefig("output/model_comparison_cv.png")
plt.close()

# ==============================
# FINAL RESULTS
# ==============================
print("\n=== FINAL TEST ACCURACY ===")
for model, score in results.items():
    print(f"{model}: {score:.2f}")

print("\n=== FINAL CROSS-VALIDATION ACCURACY ===")
for model, score in cv_results.items():
    print(f"{model}: {score:.2f}")