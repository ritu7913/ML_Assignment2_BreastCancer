# Breast Cancer Classification — ML Assignment 2

## a. Problem Statement

Breast cancer diagnosis relies on distinguishing **malignant** from **benign**
tumors based on measurements taken from digitized images of a breast mass
(fine needle aspirate). This project treats this as a **binary classification
problem**: given 30 numeric features describing cell nuclei characteristics,
predict whether a tumor is malignant (0) or benign (1). Five classification
models are implemented, evaluated, and compared, and the results are exposed
through an interactive Streamlit web app.

## b. Dataset Description

- **Source:** Breast Cancer Wisconsin (Diagnostic) Data Set, available directly
  through `sklearn.datasets.load_breast_cancer()` (originally from the UCI
  Machine Learning Repository).
- **Instances:** 569 (≥ 500 required)
- **Features:** 30 numeric features (≥ 12 required) — computed from digitized
  images of fine needle aspirates, e.g. `mean radius`, `mean texture`,
  `mean perimeter`, `mean area`, `mean smoothness`, `worst concavity`, etc.
- **Target:** Binary — `0 = malignant`, `1 = benign`
- **Class balance:** 212 malignant / 357 benign (moderately imbalanced, not severe)
- **Split:** 80% train (455 rows) / 20% test (114 rows), stratified by class

## c. GitHub Repository Link

`https://github.com/ritu7913/ML_Assignment2_BreastCancer`

## d. Models Used

All 5 models were trained on the same 80/20 train-test split of the dataset
above. Logistic Regression and kNN were trained on **standardized** features
(`StandardScaler`); Decision Tree, Naive Bayes, and Random Forest were trained
on raw features (scale-invariant models).

> **Note on model count:** Section 1 of the assignment brief references
> "6 ML models," but Section 2 explicitly lists only 5 named classifiers
> (Logistic Regression, Decision Tree, kNN, Naive Bayes, Random Forest —
> Ensemble). This was confirmed as a typo in the assignment document via
> course support — 5 models is the correct and complete requirement. All 5
> are implemented below.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| kNN | 0.9561 | 0.9788 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble) | 0.9561 | 0.9931 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Achieved the **highest accuracy (98.25%) and MCC (0.9623)** of all models. This suggests the classes are close to linearly separable once features are standardized — the decision boundary between malignant and benign cells can largely be captured by a weighted linear combination of the 30 features. |
| Decision Tree | Weakest performer across every metric (Accuracy 91.2%, MCC 0.82). A single tree with limited depth tends to overfit or underfit on this data; it partitions the feature space with axis-aligned splits, which is less efficient than a linear boundary here and makes it more sensitive to noise in individual features. |
| kNN | Strong performance (Accuracy 95.6%, F1 0.9655) after feature scaling. Because kNN relies on Euclidean distance, standardization was essential — without it, features with larger numeric ranges (e.g. `mean area`) would dominate the distance calculation. Performs well since malignant/benign cases form fairly compact clusters in feature space. |
| Naive Bayes | Solid performance (Accuracy 93.9%) despite its strong independence assumption between features, which is technically violated here since many of the 30 features (e.g. mean/worst versions of the same measurement) are correlated. It still does reasonably well and had the second-highest AUC (0.9878), suggesting good probability calibration even if hard predictions are slightly less accurate. |
| Random Forest (Ensemble) | Tied with kNN on Accuracy/F1 but had the **second-highest AUC (0.9931)**, just behind Logistic Regression. As an ensemble of many decision trees, it corrects for the overfitting/instability seen in the single Decision Tree, trading some interpretability for robustness and better generalization. |
| **Overall Winner for this dataset** | **Logistic Regression** — best across 5 of 6 metrics (Accuracy, Precision, Recall, F1, MCC) and a near-perfect AUC (0.9954). The dataset's near-linear separability plays directly to its strengths, and it remains the simplest, most interpretable, and fastest model to train/deploy here. |

## Streamlit App Features

Beyond the four required elements (CSV upload, model dropdown, metrics display,
confusion matrix), the app includes:

- **Three-tab layout** — *Single Model*, *Leaderboard*, and *Preview Data* —
  instead of one long scrolling page
- **Adjustable decision threshold slider** — lets you move the classification
  cutoff away from the default 0.5 and see precision/recall/F1/MCC and the
  confusion matrix recompute live, demonstrating the precision-recall trade-off
- **Per-model description expander** — a short explanation of how each
  algorithm works, shown on demand
- **Interactive Plotly visuals** — a confusion matrix heatmap and an
  accuracy-comparison bar chart on the Leaderboard tab (in place of static
  matplotlib images)
- **Downloadable leaderboard** — the all-model comparison table can be
  exported as CSV directly from the app
- **Custom light theme** (`.streamlit/config.toml`) with a locked toolbar so
  the app always renders in the intended color scheme

## Repository Structure

```
project-folder/
│-- app.py                          # Streamlit app (tabs, threshold slider, metrics, confusion matrix, leaderboard)
│-- requirements.txt
│-- README.md
│-- test_data.csv                   # held-out 20% test split with true 'target' labels
│-- comparison_metrics.csv          # metrics table in CSV form
│-- .streamlit/
│   └-- config.toml                 # custom light theme + locked toolbar
│-- model/                          # training source code for each model (*.py)
│   │-- data_utils.py               # shared data load/split/scale helpers (same split for all models)
│   │-- logistic_regression.py      # Model 1
│   │-- decision_tree.py            # Model 2
│   │-- knn.py                      # Model 3
│   │-- naive_bayes.py              # Model 4
│   │-- random_forest.py            # Model 5 (Ensemble)
│   │-- train_all.py                # convenience: runs all 5 scripts + rebuilds comparison_metrics.csv
│   └-- saved_models/                # trained model artifacts (generated by model/*.py, used by app.py)
│       │-- logistic_regression.pkl
│       │-- decision_tree.pkl
│       │-- knn.pkl
│       │-- naive_bayes.pkl
│       │-- random_forest_ensemble.pkl
│       │-- scaler.pkl              # fitted StandardScaler (for LR & kNN)
│       └-- needs_scaling.pkl       # dict flagging which models need scaled input
```

## How to Reproduce

```bash
pip install -r requirements.txt
python model/train_all.py          # trains all 5 models, saves them to model/saved_models/,
                                    # regenerates test_data.csv + comparison_metrics.csv
streamlit run app.py                # runs the app locally (picks up .streamlit/config.toml automatically)
```

Each model can also be trained individually, e.g. `python model/logistic_regression.py`.

## Live Streamlit App

`https://ml-assignment2-breast-cancer-classifier.streamlit.app/`
