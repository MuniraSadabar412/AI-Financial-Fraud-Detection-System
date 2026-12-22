# 💳 AI Financial Fraud Detection System

An end-to-end Machine Learning project that identifies potentially fraudulent credit card transactions using Python, Random Forest, SMOTE, and an interactive Streamlit dashboard.

## 🚀 Project Overview

Credit card fraud is a major challenge in digital payment systems. Since fraudulent transactions represent only a small proportion of all transactions, detecting them accurately is difficult.

This project uses Machine Learning techniques to analyze transaction patterns and classify transactions as:

- **Legitimate (0)**
- **Fraudulent (1)**

The system includes data preprocessing, exploratory data analysis, handling class imbalance, model training, evaluation, and an interactive dashboard for fraud prediction.

## 🎯 Project Objectives

- Analyze credit card transaction data.
- Perform Exploratory Data Analysis (EDA).
- Clean and preprocess the dataset.
- Handle class imbalance using SMOTE.
- Train a Random Forest classification model.
- Evaluate the model using classification metrics.
- Build an interactive dashboard using Streamlit.
- Support single and batch transaction predictions.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Imbalanced Data | SMOTE (Imbalanced-learn) |
| Model Storage | Joblib |
| Dashboard | Streamlit |
| Development Tools | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 📊 Project Workflow

1. **Data Collection:** Load the credit card transaction dataset.
2. **Data Understanding:** Examine dataset dimensions, data types, and statistical information.
3. **EDA:** Analyze class distribution, transaction amounts, and feature correlations.
4. **Preprocessing:** Check missing values and duplicates, split data, and scale selected features.
5. **Imbalance Handling:** Apply SMOTE to the training data.
6. **Model Development:** Train a Random Forest classifier.
7. **Model Evaluation:** Evaluate predictions using accuracy, precision, recall, F1-score, and ROC-AUC.
8. **Dashboard Development:** Build an interactive Streamlit application for fraud analysis and prediction.

## 🧠 Machine Learning Approach

**Random Forest Classifier**

Random Forest is an ensemble learning algorithm that combines multiple decision trees to perform classification.

**SMOTE (Synthetic Minority Over-sampling Technique)**

SMOTE is used to address class imbalance by generating synthetic examples of the minority class in the training data.

The test dataset remains untouched during SMOTE application to ensure fair model evaluation.

## 📈 Model Performance

The baseline Random Forest model achieved the following results on the original test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.9471% |
| Precision | 91.1392% |
| Recall | 75.7895% |
| F1-Score | 82.7586% |
| ROC-AUC | 0.9662 |

**Threshold Experiment:** A separate experiment using a 0.30 probability threshold achieved 81.05% recall and 77.00% precision. This demonstrates the trade-off between detecting more fraud cases and generating additional false alarms.

## 📊 Streamlit Dashboard Features

- Professional dark navy and teal interface.
- Transaction overview and KPI cards.
- Fraud distribution charts.
- Single transaction prediction.
- Batch transaction analysis through CSV upload.
- Downloadable prediction reports.
- Model performance metrics.
- Confusion matrix visualization.

## 📁 Project Structure

```text
AI-Financial-Fraud-Detection-System/
│
├── 01_Fraud_Detection.ipynb
├── app.py
├── fraud_detection_model.pkl
├── scaler.pkl
├── model_evaluation_results.csv
├── confusion_matrix.csv
├── requirements.txt
├── README.md
└── .gitignore
```

The original dataset is not included in this repository.

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/MuniraSadabar412/AI-Financial-Fraud-Detection-System.git
```

**2. Navigate to the project folder**

```bash
cd AI-Financial-Fraud-Detection-System
```

**3. Create a virtual environment (recommended)**

```bash
python -m venv .venv
```

**4. Activate the environment**

Windows:

```bash
.venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the Streamlit dashboard**

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

`http://localhost:8501`

## 📂 Dataset

The project uses a credit card transaction dataset containing anonymized transaction features and a target column named `Class`.

- `0` represents legitimate transactions.
- `1` represents fraudulent transactions.
- `Time` and `Amount` are transaction-related features.
- `V1` to `V28` are anonymized PCA-transformed features.

The dataset is excluded from this repository because of its size.

## 🔮 Future Improvements

- Deploy the dashboard online.
- Improve fraud detection recall.
- Experiment with additional classification algorithms.
- Add explainable AI techniques.
- Improve real-time transaction monitoring.

## 👩‍💻 Author

**Munira Sadabarwala**

B.Tech – Information Technology

GitHub: [MuniraSadabar412](https://github.com/MuniraSadabar412)

---

⭐ If you find this project useful, consider giving the repository a star!
