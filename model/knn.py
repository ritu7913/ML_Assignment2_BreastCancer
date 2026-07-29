"""
Model 3: K-Nearest Neighbor Classifier
Run from the project-folder root:  python model/knn.py
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
from data_utils import (
    load_and_split, get_or_fit_scaler, save_model,
    update_needs_scaling, export_test_csv
)

MODEL_NAME = "kNN"
NEEDS_SCALING = True  # kNN uses distance -> scale features

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()
    export_test_csv(X_test, y_test)

    scaler = get_or_fit_scaler(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=5)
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

    save_model(model, "knn.pkl")
    update_needs_scaling(MODEL_NAME, NEEDS_SCALING)
