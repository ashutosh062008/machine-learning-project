import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Tile Defect Checker",
    page_icon="🧱",
    layout="wide",
)

st.title("🧱 Tile Defect Checker")
st.caption(
    "Case Study No. 171 | AdaBoost Tile Defect Classifier for a Ceramic Factory "
    "(ITM Skills University – ML Fundamentals, Module VIII, CO5)"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ceramic_tiles.csv"
MODEL_PATH = BASE_DIR / "models" / "adaboost_model.pkl"
FEATURES = [
    "surface_roughness",
    "colour_deviation",
    "edge_chip_count",
    "kiln_temperature",
]
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Data Loading & Cleaning (Cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_and_split_data():
    """Load ceramic_tiles.csv, remove calibration runs, and split 80/20."""
    raw_df = pd.read_csv(DATA_PATH)
    calib_mask = (raw_df["surface_roughness"] < 0) | (raw_df["kiln_temperature"] <= 0)
    clean_df = raw_df[~calib_mask].dropna().reset_index(drop=True)

    X = clean_df[FEATURES]
    y = clean_df["defect_flag"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test, len(raw_df), int(calib_mask.sum())


@st.cache_resource
def load_saved_model():
    """Load the pre-trained AdaBoost model saved by the notebook."""
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None


@st.cache_resource
def train_adaboost_for_estimators(n_estimators: int):
    """Train AdaBoostClassifier with the user-selected number of estimators."""
    X_train, X_test, y_train, y_test, _, _ = load_and_split_data()
    clf = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
        n_estimators=n_estimators,
        learning_rate=1.0,
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1),
        "recall": recall_score(y_test, y_pred, pos_label=1),
        "f1": f1_score(y_test, y_pred, pos_label=1),
        "cm": confusion_matrix(y_test, y_pred),
    }
    return clf, metrics


@st.cache_data
def compute_error_curve():
    """Compute actual test error (1 - accuracy) for 10 to 200 estimators."""
    X_train, X_test, y_train, y_test, _, _ = load_and_split_data()
    est_range = list(range(10, 201, 10))
    errors = []
    for n_est in est_range:
        clf = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
            n_estimators=n_est,
            learning_rate=1.0,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_train, y_train)
        errors.append(1.0 - accuracy_score(y_test, clf.predict(X_test)))
    return est_range, errors


# Load data & saved model
X_train, X_test, y_train, y_test, total_rows, calib_removed = load_and_split_data()
_ = load_saved_model()

# ---------------------------------------------------------------------------
# Sidebar: Sensor Inputs & Boosting Rounds
# ---------------------------------------------------------------------------
st.sidebar.header("Sensor Readings & Model Config")

surface_roughness = st.sidebar.slider(
    "Surface Roughness (Ra, µm)", min_value=0.5, max_value=6.0, value=2.0, step=0.1
)
colour_deviation = st.sidebar.slider(
    "Colour Deviation (ΔE)", min_value=0.1, max_value=6.0, value=1.4, step=0.1
)
edge_chip_count = st.sidebar.slider(
    "Edge Chip Count", min_value=0, max_value=5, value=0, step=1
)
kiln_temperature = st.sidebar.slider(
    "Kiln Temperature (°C)", min_value=1050.0, max_value=1320.0, value=1185.0, step=1.0
)

st.sidebar.markdown("---")
n_estimators = st.sidebar.slider(
    "Number of Estimators (Boosting Rounds)",
    min_value=10,
    max_value=200,
    value=100,
    step=10,
)

# Train/fetch AdaBoost model for the selected n_estimators
active_model, metrics = train_adaboost_for_estimators(n_estimators)

# ---------------------------------------------------------------------------
# Main Layout: Prediction & Evaluation
# ---------------------------------------------------------------------------
col_pred, col_info = st.columns([1, 1])

with col_pred:
    st.subheader("Tile Quality Prediction")
    input_df = pd.DataFrame(
        [
            {
                "surface_roughness": surface_roughness,
                "colour_deviation": colour_deviation,
                "edge_chip_count": edge_chip_count,
                "kiln_temperature": kiln_temperature,
            }
        ]
    )
    st.dataframe(input_df, use_container_width=True, hide_index=True)

    if st.button("Predict", type="primary", use_container_width=True):
        prediction = active_model.predict(input_df)[0]
        proba = active_model.predict_proba(input_df)[0]
        if prediction == 0:
            st.success(
                f"**PASS** — Tile meets quality standards "
                f"(Confidence: {proba[0] * 100:.1f}%)"
            )
        else:
            st.error(
                f"**DEFECT** — Tile flagged for rejection "
                f"(Confidence: {proba[1] * 100:.1f}%)"
            )

with col_info:
    st.subheader(f"Model Information (n_estimators = {n_estimators})")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    m2.metric("Precision", f"{metrics['precision']:.3f}")
    m3.metric("Recall", f"{metrics['recall']:.3f}")
    m4.metric("F1-Score (Defect)", f"{metrics['f1']:.3f}")

    st.caption(
        f"Dataset: {total_rows} raw records → {calib_removed} calibration runs removed → "
        f"{len(X_train) + len(X_test)} clean records ({len(X_train)} train / {len(X_test)} test)."
    )

    cm_df = pd.DataFrame(
        metrics["cm"],
        index=["Actual PASS", "Actual DEFECT"],
        columns=["Predicted PASS", "Predicted DEFECT"],
    )
    st.dataframe(cm_df, use_container_width=True)

# ---------------------------------------------------------------------------
# Test Error Curve Visualization
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Test Error vs. Number of Boosting Rounds (10 to 200)")

est_range, test_errors = compute_error_curve()
selected_err = 1.0 - metrics["accuracy"]

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(est_range, test_errors, marker="o", color="#d9534f", linewidth=2, label="Test Error")
ax.scatter(
    [n_estimators],
    [selected_err],
    color="#0275d8",
    s=120,
    zorder=5,
    label=f"Selected (n={n_estimators}, err={selected_err:.3f})",
)
ax.set_title("AdaBoost Test Error Curve")
ax.set_xlabel("Number of Estimators (Boosting Rounds)")
ax.set_ylabel("Test Error (1 - Accuracy)")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend()
plt.tight_layout()
st.pyplot(fig)
