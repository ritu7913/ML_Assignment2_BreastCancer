"""
Streamlit app for Assignment 2.
Features:
  a. Upload a test CSV
  b. Choose a model from a dropdown
  c. See evaluation metrics
  d. See a confusion matrix / classification report

Dataset used to train the underlying models: Breast Cancer Wisconsin
(Diagnostic) dataset (30 features, 569 instances, binary classification:
0 = malignant, 1 = benign).
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

st.set_page_config(page_title="Classification Model Explorer", layout="wide")

st.title("🔬 Breast Cancer Classification — Model Explorer")
st.markdown(
    "Upload the provided `test_data.csv`, pick a model, and view its "
    "evaluation metrics + confusion matrix. Target column: **`target`** "
    "(0 = malignant, 1 = benign)."
)


# Load trained models + scaler (cached so it only loads once)

MODEL_FILES = {
    "Logistic Regression": "saved_models/logistic_regression.pkl",
    "Decision Tree": "saved_models/decision_tree.pkl",
    "kNN": "saved_models/knn.pkl",
    "Naive Bayes": "saved_models/naive_bayes.pkl",
    "Random Forest (Ensemble)": "saved_models/random_forest_ensemble.pkl",
}

@st.cache_resource
def load_artifacts():
    models = {}
    for name, path in MODEL_FILES.items():
        with open(path, "rb") as f:
            models[name] = pickle.load(f)
    with open("saved_models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("saved_models/needs_scaling.pkl", "rb") as f:
        needs_scaling = pickle.load(f)
    return models, scaler, needs_scaling

models, scaler, needs_scaling = load_artifacts()


# a. Dataset upload

st.sidebar.header("1️⃣ Upload test data")
uploaded_file = st.sidebar.file_uploader("Upload test_data.csv", type=["csv"])


# b. Model selection dropdown

st.sidebar.header("2️⃣ Choose a model")
model_choice = st.sidebar.selectbox("Model", list(models.keys()))

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if "target" not in df.columns:
        st.error("Uploaded CSV must contain a 'target' column with true labels.")
    else:
        X = df.drop(columns=["target"])
        y_true = df["target"]

        model = models[model_choice]
        if needs_scaling[model_choice]:
            X_input = scaler.transform(X)
        else:
            X_input = X

        y_pred = model.predict(X_input)
        y_proba = model.predict_proba(X_input)[:, 1]

        # c. Evaluation metrics
        
        st.header(f"📊 Results — {model_choice}")

        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.4f}")
        col2.metric("AUC", f"{roc_auc_score(y_true, y_proba):.4f}")
        col3.metric("Precision", f"{precision_score(y_true, y_pred):.4f}")
        col4.metric("Recall", f"{recall_score(y_true, y_pred):.4f}")
        col5.metric("F1 Score", f"{f1_score(y_true, y_pred):.4f}")
        col6.metric("MCC", f"{matthews_corrcoef(y_true, y_pred):.4f}")

        # d. Confusion matrix + classification report
        
        left, right = st.columns(2)

        with left:
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(4, 3.5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Malignant (0)", "Benign (1)"],
                        yticklabels=["Malignant (0)", "Benign (1)"], ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

        with right:
            st.subheader("Classification Report")
            report = classification_report(y_true, y_pred, output_dict=True)
            st.dataframe(pd.DataFrame(report).transpose().round(3))

        
        # Bonus: compare ALL models on the uploaded data
        
        st.header("📈 Compare all models on this uploaded data")
        rows = []
        for name, mdl in models.items():
            Xi = scaler.transform(X) if needs_scaling[name] else X
            yp = mdl.predict(Xi)
            ypr = mdl.predict_proba(Xi)[:, 1]
            rows.append({
                "Model": name,
                "Accuracy": round(accuracy_score(y_true, yp), 4),
                "AUC": round(roc_auc_score(y_true, ypr), 4),
                "Precision": round(precision_score(y_true, yp), 4),
                "Recall": round(recall_score(y_true, yp), 4),
                "F1": round(f1_score(y_true, yp), 4),
                "MCC": round(matthews_corrcoef(y_true, yp), 4),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Model"))

else:
    st.info("👈 Upload `test_data.csv` (provided in the GitHub repo) from the sidebar to get started.")
    st.markdown("""
    **About this app**
    - Trained on the Breast Cancer Wisconsin (Diagnostic) dataset (569 instances, 30 features).
    - 5 classification models were trained: Logistic Regression, Decision Tree,
      kNN, Naive Bayes, and Random Forest (Ensemble).
    - Upload the test CSV to see live predictions, metrics, and confusion matrices
      for any model, plus a side-by-side comparison of all 5.
    """)
