
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------

@st.cache_resource
def load_model():
    model = joblib.load("fraud_detection_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_model()
except Exception as e:
    st.error(f"Unable to load model or scaler: {e}")
    st.stop()

# -------------------------------
# DASHBOARD HEADER
# -------------------------------

st.title("💳 Credit Card Fraud Detection System")

st.markdown("""
Welcome to the Credit Card Fraud Detection System.

This application uses a trained Random Forest machine learning
model to identify potentially fraudulent transactions.
""")

st.divider()

# -------------------------------
# MODEL PERFORMANCE
# -------------------------------

st.subheader("📊 Model Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", "99.95%")
c2.metric("Precision", "91.14%")
c3.metric("Recall", "75.79%")
c4.metric("ROC-AUC", "0.9662")

st.caption(
    "Baseline model evaluation results on the original test dataset."
)

st.divider()

# -------------------------------
# TRANSACTION INPUT
# -------------------------------

st.subheader("🔍 Transaction Analysis")

st.info(
    "Enter all 30 model features. V1–V28 must be genuine "
    "PCA-transformed transaction values, not arbitrary numbers."
)

with st.form("fraud_detection_form"):

    st.markdown("### Basic Transaction Information")

    col1, col2 = st.columns(2)

    with col1:
        time = st.number_input(
            "Transaction Time (seconds)",
            min_value=0.0,
            value=0.0
        )

    with col2:
        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=0.0
        )

    st.markdown("### PCA Features (V1–V28)")

    features = {}

    for start in range(1, 29, 4):
        cols = st.columns(4)

        for j, col in enumerate(cols):
            feature_num = start + j

            with col:
                features[f"V{feature_num}"] = st.number_input(
                    f"V{feature_num}",
                    value=0.0,
                    format="%.6f"
                )

    st.markdown("### Prediction Settings")

    threshold = st.selectbox(
        "Fraud Detection Threshold",
        options=[0.30, 0.50],
        index=1,
        format_func=lambda x: f"{x:.2f}"
    )

    submitted = st.form_submit_button(
        "🔍 Detect Fraud",
        use_container_width=True
    )

# -------------------------------
# PREDICTION
# -------------------------------

if submitted:

    input_data = {
        "Time": time,
        "V1": features["V1"],
        "V2": features["V2"],
        "V3": features["V3"],
        "V4": features["V4"],
        "V5": features["V5"],
        "V6": features["V6"],
        "V7": features["V7"],
        "V8": features["V8"],
        "V9": features["V9"],
        "V10": features["V10"],
        "V11": features["V11"],
        "V12": features["V12"],
        "V13": features["V13"],
        "V14": features["V14"],
        "V15": features["V15"],
        "V16": features["V16"],
        "V17": features["V17"],
        "V18": features["V18"],
        "V19": features["V19"],
        "V20": features["V20"],
        "V21": features["V21"],
        "V22": features["V22"],
        "V23": features["V23"],
        "V24": features["V24"],
        "V25": features["V25"],
        "V26": features["V26"],
        "V27": features["V27"],
        "V28": features["V28"],
        "Amount": amount
    }

    input_df = pd.DataFrame([input_data])

    # Maintain the original training feature order
    input_df = input_df[
        ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    ]

    # Scale Time and Amount
    input_df[["Time", "Amount"]] = scaler.transform(
        input_df[["Time", "Amount"]]
    )

    # Predict fraud probability
    probability = model.predict_proba(input_df)[0][1]

    prediction = int(probability >= threshold)

    st.divider()
    st.subheader("📋 Prediction Result")

    st.metric(
        "Fraud Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    if prediction == 1:
        st.error(
            "⚠️ Potential Fraudulent Transaction Detected!"
        )
    else:
        st.success(
            "✅ Transaction Classified as Legitimate"
        )

    st.caption(
        f"Decision threshold: {threshold:.2f}"
    )

    st.warning(
        "This is a machine learning prediction for demonstration. "
        "It is not a confirmed fraud determination. "
        "The prediction is only meaningful when genuine transaction "
        "features are supplied."
    )

st.divider()

st.markdown("""
### About This Project

**Machine Learning Algorithm:** Random Forest Classifier

**Imbalance Handling:** SMOTE

**Programming Language:** Python

**Libraries:** Pandas, NumPy, Scikit-learn, Joblib and Streamlit

**Project:** Credit Card Fraud Detection System
""")
