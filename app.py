
import pickle

import pandas as pd
import streamlit as st
import plotly.figure_factory as ff
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)

st.set_page_config(page_title="Breast Cancer Model Explorer", page_icon="🔬", layout="wide")

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: #f7f9fc;
        border: 1px solid #e6e9f0;
        border-radius: 10px;
        padding: 12px 10px;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] div {
        color: #1f2a44 !important;
    }
    .section-badge {
        display: inline-block;
        background-color: #c7d2fe;
        color: #1e2266;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.5px;
        padding: 3px 10px;
        border-radius: 10px;
        margin-bottom: 6px;
    }
    .step-title {
        margin-top: 4px;
        margin-bottom: 0.4rem;
        font-size: 1.5rem;
        font-weight: 600;
        color: #1f2a44;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BANNER_SVG = """
<svg viewBox="0 0 680 140" xmlns="http://www.w3.org/2000/svg" style="width:100%;">
  <rect x="0" y="0" width="680" height="140" rx="14" fill="#dbe4ff"/>
  <g stroke="#2f37a8" stroke-width="3" fill="none" stroke-linecap="round">
    <path d="M60 30 C90 55, 30 75, 60 100"/>
    <path d="M100 30 C70 55, 130 75, 100 100"/>
    <line x1="66" y1="38" x2="94" y2="38"/>
    <line x1="63" y1="52" x2="97" y2="52"/>
    <line x1="63" y1="78" x2="97" y2="78"/>
    <line x1="66" y1="92" x2="94" y2="92"/>
  </g>
  <circle cx="60" cy="30" r="4" fill="#2f37a8"/>
  <circle cx="100" cy="30" r="4" fill="#2f37a8"/>
  <circle cx="60" cy="100" r="4" fill="#2f37a8"/>
  <circle cx="100" cy="100" r="4" fill="#2f37a8"/>
  <text x="150" y="65" font-family="sans-serif" font-size="24" font-weight="700" fill="#141a4d">Breast cancer model explorer</text>
  <text x="150" y="90" font-family="sans-serif" font-size="14" fill="#2c356e">Upload test data, compare classifiers, inspect predictions</text>
</svg>
"""

st.markdown(BANNER_SVG, unsafe_allow_html=True)

st.markdown(
    "Upload the provided `test_data.csv`, pick a model, and view its "
    "evaluation metrics + confusion matrix. Target column: **`target`** "
    "(0 = malignant, 1 = benign)."
)

# Load trained models + scaler (cached so it only loads once)

MODEL_FILES = {
    "Logistic Regression": "model/saved_models/logistic_regression.pkl",
    "Decision Tree": "model/saved_models/decision_tree.pkl",
    "kNN": "model/saved_models/knn.pkl",
    "Naive Bayes": "model/saved_models/naive_bayes.pkl",
    "Random Forest (Ensemble)": "model/saved_models/random_forest_ensemble.pkl",
}


@st.cache_resource
def load_artifacts():
    models = {}
    for name, path in MODEL_FILES.items():
        with open(path, "rb") as f:
            models[name] = pickle.load(f)
    with open("model/saved_models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("model/saved_models/needs_scaling.pkl", "rb") as f:
        needs_scaling = pickle.load(f)
    return models, scaler, needs_scaling


models, scaler, needs_scaling = load_artifacts()


MODEL_DESCRIPTIONS = {
    "Logistic Regression": "A linear model that estimates the probability of malignancy "
                            "using a weighted sum of the 30 features passed through a sigmoid.",
    "Decision Tree": "Splits the feature space with a sequence of threshold rules learned "
                      "from the training data, forming a tree of yes/no decisions.",
    "kNN": "Classifies a sample by majority vote among its k nearest neighbours in "
           "feature space, after scaling.",
    "Naive Bayes": "Applies Bayes' theorem assuming features are conditionally independent "
                    "given the class — fast and surprisingly effective on this dataset.",
    "Random Forest (Ensemble)": "An ensemble of decision trees trained on random subsets of "
                                 "data/features, combined by majority vote for a more robust prediction.",
}


def plot_accuracy_bar(leaderboard_df):
    """Bar chart comparing accuracy across all trained models."""
    import plotly.express as px
    fig = px.bar(
        leaderboard_df.reset_index(),
        x="Model",
        y="Accuracy",
        color="Model",
        text="Accuracy",
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10), height=350)
    return fig


def plot_confusion_matrix(y_true, y_pred):
    """Plotly heatmap for a clean, crisp confusion matrix (no hover tooltip)."""
    labels = ["Malignant (0)", "Benign (1)"]
    cm = confusion_matrix(y_true, y_pred)
    fig = ff.create_annotated_heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale="Blues",
        showscale=False,
    )
    fig.update_traces(hoverinfo="skip")
    fig.update_layout(
        xaxis_title="Predicted",
        yaxis_title="Actual",
        margin=dict(l=10, r=10, t=40, b=10),
        height=340,
        hovermode=False,
    )
    fig.update_yaxes(autorange="reversed")
    return fig

# Sidebar — a. upload, b. model dropdown

st.sidebar.markdown(
    '<span class="section-badge">STEP 1</span>'
    '<div class="step-title">Upload test data</div>',
    unsafe_allow_html=True,
)
uploaded_file = st.sidebar.file_uploader("Upload test_data.csv", type=["csv"])

st.sidebar.markdown(
    '<span class="section-badge">STEP 2</span>'
    '<div class="step-title">Choose a model</div>',
    unsafe_allow_html=True,
)
model_choice = st.sidebar.selectbox("Model", list(models.keys()))


# Main content

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if "target" not in df.columns:
        st.error("Uploaded CSV must contain a 'target' column with true labels.")
    else:
        X = df.drop(columns=["target"])
        y_true = df["target"]

        model = models[model_choice]
        X_input = scaler.transform(X) if needs_scaling[model_choice] else X
        y_proba = model.predict_proba(X_input)[:, 1]

        tab_single, tab_leaderboard, tab_data = st.tabs(
            ["Single model", "Leaderboard", "Preview data"]
        )

        # Single model tab
        with tab_single:
            st.markdown('<span class="section-badge">RESULTS</span>', unsafe_allow_html=True)
            st.header(model_choice)

            with st.expander("What does this model do?"):
                st.write(MODEL_DESCRIPTIONS[model_choice])

            threshold = st.slider(
                "Decision threshold (probability above which a sample is classified as benign)",
                min_value=0.0, max_value=1.0, value=0.5, step=0.01,
            )
            y_pred = (y_proba >= threshold).astype(int)

            col1, col2, col3, col4, col5, col6 = st.columns(6)
            col1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.4f}")
            col2.metric("AUC", f"{roc_auc_score(y_true, y_proba):.4f}")
            col3.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.4f}")
            col4.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.4f}")
            col5.metric("F1 Score", f"{f1_score(y_true, y_pred, zero_division=0):.4f}")
            col6.metric("MCC", f"{matthews_corrcoef(y_true, y_pred):.4f}")
            st.caption(
                "AUC doesn't depend on the threshold — it's shown for reference. "
                "Moving the slider trades off precision against recall."
            )

            left, right = st.columns(2)
            with left:
                st.subheader("Confusion matrix")
                st.plotly_chart(
                    plot_confusion_matrix(y_true, y_pred),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            with right:
                st.subheader("Classification report")
                report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
                st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

        # Leaderboard tab
        with tab_leaderboard:
            st.markdown('<span class="section-badge">LEADERBOARD</span>', unsafe_allow_html=True)
            st.header("Compare all models on this uploaded data")
            rows = []
            for name, mdl in models.items():
                Xi = scaler.transform(X) if needs_scaling[name] else X
                yp = mdl.predict(Xi)
                ypr = mdl.predict_proba(Xi)[:, 1]
                rows.append({
                    "Model": name,
                    "Accuracy": round(accuracy_score(y_true, yp), 4),
                    "AUC": round(roc_auc_score(y_true, ypr), 4),
                    "Precision": round(precision_score(y_true, yp, zero_division=0), 4),
                    "Recall": round(recall_score(y_true, yp, zero_division=0), 4),
                    "F1": round(f1_score(y_true, yp, zero_division=0), 4),
                    "MCC": round(matthews_corrcoef(y_true, yp), 4),
                })
            leaderboard_df = pd.DataFrame(rows).set_index("Model")

            st.plotly_chart(
                plot_accuracy_bar(leaderboard_df),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.dataframe(leaderboard_df.style.highlight_max(axis=0, color="#d6f5d6"), use_container_width=True)

            csv_bytes = leaderboard_df.to_csv().encode("utf-8")
            st.download_button("Download leaderboard as CSV", csv_bytes, "leaderboard.csv", "text/csv")

        # Preview data tab
        with tab_data:
            st.markdown('<span class="section-badge">PREVIEW DATA</span>', unsafe_allow_html=True)
            st.header("Uploaded data")
            st.dataframe(df.head(20), use_container_width=True)
            st.caption(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")

else:
    st.info("Upload `test_data.csv` (provided in the GitHub repo) from the sidebar to get started.")

    st.markdown('<span class="section-badge">ABOUT THIS APP</span>', unsafe_allow_html=True)

    card_css = """
    <style>
    .info-card {
        background-color: #f7f9fc;
        border: 1px solid #e6e9f0;
        border-radius: 12px;
        padding: 18px 16px;
        height: 100%;
    }
    .info-card h4 {
        margin-top: 0;
        margin-bottom: 8px;
        color: #1f2a44;
        font-size: 16px;
    }
    .info-card p {
        color: #33415c;
        font-size: 14px;
        margin-bottom: 0;
    }
    </style>
    """
    st.markdown(card_css, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """<div class="info-card"><h4>Dataset</h4>
            <p>Breast Cancer Wisconsin (Diagnostic) — 569 instances, 30 numeric features,
            binary target (malignant / benign).</p></div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """<div class="info-card"><h4>Models</h4>
            <p>Five trained classifiers: Logistic Regression, Decision Tree, kNN,
            Naive Bayes, and Random Forest (Ensemble).</p></div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """<div class="info-card"><h4>What you get</h4>
            <p>Live predictions, evaluation metrics, and confusion matrices per model,
            plus a side-by-side leaderboard of all five.</p></div>""",
            unsafe_allow_html=True,
        )
