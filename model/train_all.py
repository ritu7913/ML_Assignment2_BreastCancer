"""
Convenience runner: trains all 5 models one after another and writes
comparison_metrics.csv. Equivalent to running each script individually.
Run from the project-folder root:  python model/train_all.py
"""

import subprocess
import sys
import os
import pickle
import pandas as pd
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)

sys.path.append(os.path.dirname(__file__))
from data_utils import load_and_split, SAVED_MODELS_DIR

SCRIPTS = [
    "logistic_regression.py",
    "decision_tree.py",
    "knn.py",
    "naive_bayes.py",
    "random_forest.py",
]

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest_ensemble.pkl",
}

if __name__ == "__main__":
    here = os.path.dirname(__file__)
    for script in SCRIPTS:
        print(f"\n=== Running {script} ===")
        subprocess.run([sys.executable, os.path.join(here, script)], check=True)

    # Rebuild comparison_metrics.csv from the freshly saved models
    X_train, X_test, y_train, y_test = load_and_split()
    with open(os.path.join(SAVED_MODELS_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(SAVED_MODELS_DIR, "needs_scaling.pkl"), "rb") as f:
        needs_scaling = pickle.load(f)

    rows = []
    for name, fname in MODEL_FILES.items():
        with open(os.path.join(SAVED_MODELS_DIR, fname), "rb") as f:
            model = pickle.load(f)
        X_in = scaler.transform(X_test) if needs_scaling[name] else X_test
        y_pred = model.predict(X_in)
        y_proba = model.predict_proba(X_in)[:, 1]
        rows.append({
            "ML Model Name": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "AUC": round(roc_auc_score(y_test, y_proba), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "F1": round(f1_score(y_test, y_pred), 4),
            "MCC": round(matthews_corrcoef(y_test, y_pred), 4),
        })

    pd.DataFrame(rows).to_csv("comparison_metrics.csv", index=False)
    print("\nSaved comparison_metrics.csv")
