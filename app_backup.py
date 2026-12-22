
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FraudGuard | AI Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111B2E;
    border-right: 1px solid #263650;
}

[data-testid="stMetric"] {
    background-color: #152238;
    border: 1px solid #263B59;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #A8B8CE;
}

[data-testid="stMetricValue"] {
    color: #60A5FA;
}

h1, h2, h3 {
    color: #F8FAFC;
}

p, label {
    color: #CBD5E1;
}

.stButton > button {
    background: linear-gradient(90deg, #2563EB, #0EA5E9);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #1D4ED8;
    color: white;
}

div[data-testid="stForm"] {
    background-color: #111B2E;
    border: 1px solid #263B59;
    padding: 20px;
    border-radius: 12px;
}

hr {
    border-color: #263B59;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL AND SCALER
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "fraud_detection_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    return model, scaler


try:
    model, scaler = load_model()
except Exception as e:
    st.error(f"Unable to load model or scaler: {e}")
    st.stop()


# ==========================================
# 4. FEATURE CONFIGURATION
# ==========================================

FEATURE_COLUMNS = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

# ==========================================
# 5. SIDEBAR
# ==========================================

st.sidebar.markdown("# 🛡️ FraudGuard")
st.sidebar.caption("AI-Powered Financial Security")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Profile",
        "Single Transaction",
        "Batch Analysis",
        "Model Performance"
    ]
)

st.sidebar.markdown("---")

threshold = st.sidebar.slider(
    "Fraud Detection Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05
)

st.sidebar.caption(
    "Lower threshold generally detects more fraud "
    "but may increase false alerts."
)

st.sidebar.markdown("---")
st.sidebar.success("Random Forest Model Loaded")


# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    "<h1>🛡️ FraudGuard Analytics</h1>",
    unsafe_allow_html=True
)

st.caption(
    "Intelligent Credit Card Fraud Detection & Transaction Monitoring"
)

st.markdown("---")


# ==========================================
# 7. DASHBOARD OVERVIEW
# ==========================================

if page == "Profile":

    st.subheader("📊 System Overview")

    st.write(
        "Monitor machine learning performance and "
        "analyze the capabilities of your fraud detection system."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Model Accuracy", "99.95%")
    c2.metric("Precision", "91.14%")
    c3.metric("Recall", "75.79%")
    c4.metric("ROC-AUC", "0.9662")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Model Information")

        st.markdown("""
        **Algorithm:** Random Forest Classifier

        **Number of Trees:** 100

        **Imbalance Handling:** SMOTE

        **Feature Scaling:** StandardScaler

        **Prediction Classes:**
        - 0: Legitimate
        - 1: Fraudulent
        """)

    with right:
        st.subheader("Detection Configuration")

        st.metric(
            "Current Decision Threshold",
            f"{threshold:.2f}"
        )

        st.info(
            "The threshold determines the probability "
            "at which a transaction is flagged as potentially fraudulent."
        )

    st.markdown("---")

    st.subheader("Model Evaluation Summary")

    performance = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        "Score": [
            99.9471,
            91.1392,
            75.7895,
            82.7586,
            96.6204
        ]
    })

    st.bar_chart(
        performance.set_index("Metric")
    )


# ==========================================
# 8. SINGLE TRANSACTION PREDICTION
# ==========================================

elif page == "Single Transaction":

    st.subheader("🔍 Single Transaction Analysis")

    st.write(
        "Enter the transaction's original model features "
        "to check its predicted fraud probability."
    )

    st.warning(
        "For meaningful predictions, use genuine transaction "
        "features. V1–V28 are PCA-transformed values, not "
        "ordinary transaction details. Zero defaults are placeholders."
    )

    with st.form("transaction_form"):

        st.markdown("### Basic Transaction Details")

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

        st.markdown("### PCA Features")

        features = {}

        with st.expander("Enter V1 to V14", expanded=False):
            for i in range(1, 15):
                features[f"V{i}"] = st.number_input(
                    f"V{i}",
                    value=0.0,
                    format="%.6f",
                    key=f"single_v{i}"
                )

        with st.expander("Enter V15 to V28", expanded=False):
            for i in range(15, 29):
                features[f"V{i}"] = st.number_input(
                    f"V{i}",
                    value=0.0,
                    format="%.6f",
                    key=f"single_v{i}"
                )

        submitted = st.form_submit_button(
            "🔍 Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        input_data = {
            "Time": time,
            **features,
            "Amount": amount
        }

        input_df = pd.DataFrame(
            [input_data],
            columns=FEATURE_COLUMNS
        )

        input_df[["Time", "Amount"]] = scaler.transform(
            input_df[["Time", "Amount"]]
        )

        probability = model.predict_proba(input_df)[0][1]

        prediction = int(probability >= threshold)

        st.markdown("---")
        st.subheader("Prediction Results")

        c1, c2 = st.columns(2)

        c1.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )

        c2.metric(
            "Decision Threshold",
            f"{threshold:.2f}"
        )

        st.progress(float(probability))

        if prediction == 1:
            st.error(
                "🚨 Potential Fraudulent Transaction Detected"
            )
        else:
            st.success(
                "✅ Transaction Classified as Legitimate"
            )

        st.caption(
            "This is a model prediction, not a confirmed fraud determination."
        )


# ==========================================
# 9. BATCH TRANSACTION ANALYSIS
# ==========================================

elif page == "Batch Analysis":

    st.subheader("📁 Batch Transaction Analysis")

    st.write(
        "Upload a CSV containing multiple transactions "
        "with the same 30 input features used during training."
    )

    st.info(
        "Required columns: Time, V1–V28 and Amount. "
        "An optional Class column will be ignored."
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            missing_columns = [
                col for col in FEATURE_COLUMNS
                if col not in uploaded_df.columns
            ]

            if missing_columns:
                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif uploaded_df.empty:
                st.error("The uploaded CSV contains no transactions.")

            else:
                input_df = uploaded_df[FEATURE_COLUMNS].copy()

                input_df = input_df.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if not np.isfinite(input_df.to_numpy()).all():
                    st.error(
                        "The transaction file contains missing, "
                        "non-numeric or infinite feature values."
                    )

                elif (input_df["Amount"] < 0).any() or (
                    input_df["Time"] < 0
                ).any():
                    st.error(
                        "Time and Amount must be non-negative."
                    )

                else:
                    st.success(
                        f"{len(input_df)} transactions uploaded successfully."
                    )

                    st.dataframe(
                        uploaded_df.head(10),
                        use_container_width=True
                    )

                    if st.button(
                        "🚀 Run Fraud Detection",
                        use_container_width=True
                    ):

                        scaled_df = input_df.copy()

                        scaled_df[["Time", "Amount"]] = (
                            scaler.transform(
                                input_df[["Time", "Amount"]]
                            )
                        )

                        probabilities = model.predict_proba(
                            scaled_df
                        )[:, 1]

                        predictions = (
                            probabilities >= threshold
                        ).astype(int)

                        results = uploaded_df.copy()

                        results["Fraud Probability (%)"] = (
                            probabilities * 100
                        ).round(2)

                        results["Prediction"] = predictions

                        results["Status"] = np.where(
                            predictions == 1,
                            "Potential Fraud",
                            "Legitimate"
                        )

                        fraud_count = int(
                            predictions.sum()
                        )

                        legitimate_count = (
                            len(predictions) - fraud_count
                        )

                        st.markdown("---")
                        st.subheader("Analysis Results")

                        a, b, c = st.columns(3)

                        a.metric(
                            "Total Transactions",
                            len(results)
                        )

                        b.metric(
                            "Potential Fraud",
                            fraud_count
                        )

                        c.metric(
                            "Legitimate",
                            legitimate_count
                        )

                        st.subheader("Transaction Distribution")

                        chart_data = pd.DataFrame({
                            "Transaction Type": [
                                "Legitimate",
                                "Potential Fraud"
                            ],
                            "Count": [
                                legitimate_count,
                                fraud_count
                            ]
                        })

                        st.bar_chart(
                            chart_data.set_index(
                                "Transaction Type"
                            )
                        )

                        st.subheader("Prediction Details")

                        st.dataframe(
                            results,
                            use_container_width=True
                        )

                        csv_data = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "⬇️ Download Prediction Results",
                            data=csv_data,
                            file_name="fraud_detection_results.csv",
                            mime="text/csv"
                        )

        except Exception as e:
            st.error(f"Unable to process file: {e}")


# ==========================================
# 10. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.subheader("📈 Model Performance Analysis")

    st.write(
        "Performance metrics from your original "
        "Random Forest evaluation."
    )

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        "Score (%)": [
            99.9471,
            91.1392,
            75.7895,
            82.7586,
            96.6204
        ]
    })

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.subheader("Threshold Comparison")

    comparison = pd.DataFrame({
        "Metric": [
            "Precision",
            "Recall",
            "F1 Score"
        ],
        "Original (0.50)": [
            91.1392,
            75.7895,
            82.7586
        ],
        "Tuned (0.30)": [
            77.0,
            81.0526,
            78.9744
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Threshold comparison is based on your previously "
        "recorded evaluation results. The current sidebar "
        "threshold can be changed independently."
    )

    st.info(
        "A lower threshold increases sensitivity to potential "
        "fraud but can also increase false positive alerts."
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    "<div style='text-align:center; color:#94A3B8;'>"
    "FraudGuard | Credit Card Fraud Detection System"
    "<br>Powered by Python, Streamlit and Random Forest"
    "</div>",
    unsafe_allow_html=True
)
