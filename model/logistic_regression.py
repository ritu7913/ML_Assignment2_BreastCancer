"""
Model 1: Logistic Regression
Run from the project-folder root:  python model/logistic_regression.py
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))  # allow `import data_utils` when run directly

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
from data_utils import (
    load_and_split, get_or_fit_scaler, save_model,
    update_needs_scaling, export_test_csv
)

MODEL_NAME = "Logistic Regression"
NEEDS_SCALING = True  # LR is distance/gradient sensitive -> scale features

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()
    export_test_csv(X_test, y_test)

    scaler = get_or_fit_scaler(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=5000, random_state=42)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]

    print(f"\n--- {MODEL_NAME} ---")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"AUC      : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score : {f1_score(y_test, y_pred):.4f}")
    print(f"MCC      : {matthews_corrcoef(y_test, y_pred):.4f}")

    save_model(model, "logistic_regression.pkl")
    update_needs_scaling(MODEL_NAME, NEEDS_SCALING)
