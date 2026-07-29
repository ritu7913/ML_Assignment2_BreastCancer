"""
Shared data loading, splitting, and scaling utility.
Every model training script in this folder imports from here so that
all 5 models are trained/evaluated on the EXACT same train-test split.
"""

import os
import pickle
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Paths (relative to project root, since scripts are run as
# `python model/train_xxx.py` from the project-folder directory)
SAVED_MODELS_DIR = "saved_models"
TEST_DATA_PATH = "test_data.csv"


def load_and_split():
    """Load the Breast Cancer Wisconsin dataset and return a stratified
    80/20 train-test split (same random_state everywhere -> reproducible)."""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


def get_or_fit_scaler(X_train):
    """Fit a StandardScaler on the training split, save it, and return it.
    If it already exists on disk (because another model script already
    fit it), reuse that one so every scaled model sees identical inputs."""
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    scaler_path = os.path.join(SAVED_MODELS_DIR, "scaler.pkl")

    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            return pickle.load(f)

    scaler = StandardScaler()
    scaler.fit(X_train)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    return scaler


def save_model(model, filename):
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    path = os.path.join(SAVED_MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved model -> {path}")


def update_needs_scaling(model_name, needs_scaling):
    """Maintain a shared dict (as .pkl) telling app.py whether a given
    model expects scaled input. Each training script updates its own entry."""
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    path = os.path.join(SAVED_MODELS_DIR, "needs_scaling.pkl")

    flags = {}
    if os.path.exists(path):
        with open(path, "rb") as f:
            flags = pickle.load(f)

    flags[model_name] = needs_scaling
    with open(path, "wb") as f:
        pickle.dump(flags, f)


def export_test_csv(X_test, y_test):
    """Write the held-out test split to test_data.csv (only needs to
    happen once; safe to call from every script since it's deterministic)."""
    df = X_test.copy()
    df["target"] = y_test.values
    df.to_csv(TEST_DATA_PATH, index=False)
    print(f"Saved test data -> {TEST_DATA_PATH} ({len(df)} rows)")
