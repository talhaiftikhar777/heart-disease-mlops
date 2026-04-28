

# ============================================================
# HEART DISEASE PREDICTION - MLOps Pipeline
# Phase 2: ML Model + MLflow Experiment Tracking
# ============================================================

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# STEP A: LOAD DATA
# ============================================================

print("=" * 50)
print("STEP 1: Loading Dataset...")
print("=" * 50)

df = pd.read_csv("C:/Users/talha Iftkhar/OneDrive/Desktop/mlops-project/data/heart_cleveland_upload.csv")

print(f"Dataset Shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nTarget Distribution:\n{df['condition'].value_counts()}")

# ============================================================
# STEP B: PREPARE DATA
# ============================================================

print("\n" + "=" * 50)
print("STEP 2: Preparing Data...")
print("=" * 50)

X = df.drop("condition", axis=1)
y = df["condition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"Training samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")
print("Scaling complete.")

# ============================================================
# HELPER: Save confusion matrix as image
# ============================================================

os.makedirs("models", exist_ok=True)   # create models/ if not exists

def save_confusion_matrix(cm, model_name):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
        ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    path = f"models/{model_name}_confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path

# ============================================================
# EXPERIMENT 1 — LOGISTIC REGRESSION
# ============================================================

print("\n" + "=" * 50)
print("STEP 3: Experiment 1 — Logistic Regression")
print("=" * 50)

mlflow.set_experiment("Heart_Disease_Prediction")

with mlflow.start_run(run_name="Logistic_Regression"):

    C_value  = 1.0
    max_iter = 1000
    solver   = "lbfgs"

    mlflow.log_param("model_type",   "Logistic Regression")
    mlflow.log_param("C",            C_value)
    mlflow.log_param("max_iter",     max_iter)
    mlflow.log_param("solver",       solver)
    mlflow.log_param("test_size",    0.2)
    mlflow.log_param("random_state", 42)
    mlflow.log_param("scaling",      "StandardScaler")

    lr_model = LogisticRegression(
        C=C_value, max_iter=max_iter,
        solver=solver, random_state=42
    )
    lr_model.fit(X_train_scaled, y_train)

    y_pred_lr = lr_model.predict(X_test_scaled)
    y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

    acc_lr = accuracy_score(y_test, y_pred_lr)
    f1_lr  = f1_score(y_test, y_pred_lr)
    auc_lr = roc_auc_score(y_test, y_prob_lr)
    cm_lr  = confusion_matrix(y_test, y_pred_lr)

    print(f"Accuracy : {acc_lr:.4f}")
    print(f"F1 Score : {f1_lr:.4f}")
    print(f"AUC      : {auc_lr:.4f}")
    print(classification_report(y_test, y_pred_lr))

    mlflow.log_metric("accuracy", acc_lr)
    mlflow.log_metric("f1_score", f1_lr)
    mlflow.log_metric("auc_roc",  auc_lr)

    mlflow.log_artifact(save_confusion_matrix(cm_lr, "Logistic_Regression"))
    mlflow.sklearn.log_model(lr_model, "logistic_regression_model")

    print("✅ Logistic Regression logged to MLflow!")

# ============================================================
# EXPERIMENT 2 — RANDOM FOREST
# ============================================================

print("\n" + "=" * 50)
print("STEP 4: Experiment 2 — Random Forest")
print("=" * 50)

with mlflow.start_run(run_name="Random_Forest"):

    n_estimators      = 100
    max_depth         = 5
    min_samples_split = 2

    mlflow.log_param("model_type",        "Random Forest")
    mlflow.log_param("n_estimators",      n_estimators)
    mlflow.log_param("max_depth",         max_depth)
    mlflow.log_param("min_samples_split", min_samples_split)
    mlflow.log_param("test_size",         0.2)
    mlflow.log_param("random_state",      42)

    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42
    )
    rf_model.fit(X_train, y_train)

    y_pred_rf = rf_model.predict(X_test)
    y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

    acc_rf = accuracy_score(y_test, y_pred_rf)
    f1_rf  = f1_score(y_test, y_pred_rf)
    auc_rf = roc_auc_score(y_test, y_prob_rf)
    cm_rf  = confusion_matrix(y_test, y_pred_rf)

    print(f"Accuracy : {acc_rf:.4f}")
    print(f"F1 Score : {f1_rf:.4f}")
    print(f"AUC      : {auc_rf:.4f}")
    print(classification_report(y_test, y_pred_rf))

    mlflow.log_metric("accuracy", acc_rf)
    mlflow.log_metric("f1_score", f1_rf)
    mlflow.log_metric("auc_roc",  auc_rf)

    # Feature importance plot
    feature_names = X.columns.tolist()
    importances   = rf_model.feature_importances_
    sorted_idx    = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [feature_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color="steelblue"
    )
    ax.set_title("Random Forest — Feature Importance")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    fi_path = "models/feature_importance.png"
    plt.savefig(fi_path)
    plt.close()

    mlflow.log_artifact(save_confusion_matrix(cm_rf, "Random_Forest"))
    mlflow.log_artifact(fi_path)
    mlflow.sklearn.log_model(rf_model, "random_forest_model")

    print("✅ Random Forest logged to MLflow!")

# ============================================================
# EXPERIMENT 3 — REPRODUCIBILITY TEST (3 identical runs)
# This proves your pipeline is reproducible — key for paper!
# ============================================================

print("\n" + "=" * 50)
print("STEP 5: Reproducibility Test — 3 identical runs")
print("=" * 50)

results = []

for run_num in range(1, 4):
    with mlflow.start_run(run_name=f"Reproducibility_Run_{run_num}"):

        mlflow.log_param("model_type",   "Random Forest")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("run_number",   run_num)

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        results.append({"run": run_num, "accuracy": acc, "f1": f1})
        print(f"  Run {run_num} → Accuracy: {acc:.4f} | F1: {f1:.4f}")

# Check reproducibility
accs = [r["accuracy"] for r in results]
print("\n📊 Reproducibility Result:")
if len(set(accs)) == 1:
    print("  ✅ ALL RUNS IDENTICAL — Reproducibility CONFIRMED!")
else:
    print("  ⚠️  Runs differ — check random seeds!")





mlflow.sklearn.log_model(
    rf_model,
    "model",
    registered_model_name="HeartDiseaseModel"
)
# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 50)
print("ALL EXPERIMENTS COMPLETE!")
print("=" * 50)
print(f"\nLogistic Regression → Accuracy:{acc_lr:.4f} | F1:{f1_lr:.4f} | AUC:{auc_lr:.4f}")
print(f"Random Forest       → Accuracy:{acc_rf:.4f} | F1:{f1_rf:.4f} | AUC:{auc_rf:.4f}")
print("\n▶ To view MLflow dashboard run:")
print("    mlflow ui")
print("    Then open → http://localhost:5000")