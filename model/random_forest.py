"""
Model 5: Ensemble Model - Random Forest
Run from the project-folder root:  python model/random_forest.py
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
from data_utils import load_and_split, save_model, update_needs_scaling, export_test_csv

MODEL_NAME = "Random Forest (Ensemble)"
NEEDS_SCALING = False  # tree-based ensemble -> scale-invariant

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()
    export_test_csv(X_test, y_test)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(f"\n--- {MODEL_NAME} ---")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"AUC      : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score : {f1_score(y_test, y_pred):.4f}")
    print(f"MCC      : {matthews_corrcoef(y_test, y_pred):.4f}")

    save_model(model, "random_forest_ensemble.pkl")
    update_needs_scaling(MODEL_NAME, NEEDS_SCALING)
