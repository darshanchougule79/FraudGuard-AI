# 🛡️ FraudGuard AI — Banking Fraud Detection

An end-to-end machine learning project for identifying potentially fraudulent banking transactions using XGBoost, advanced feature engineering, hyperparameter tuning, and Explainable AI (SHAP).

## 📌 Project Overview

FraudGuard AI is a machine learning-based banking fraud detection system developed using the IEEE-CIS Fraud Detection dataset.

The project follows an end-to-end Data Science workflow, covering exploratory data analysis, data cleaning, feature engineering, preprocessing, model development, cross-validation, hyperparameter tuning, model evaluation, threshold analysis, and model explainability.

It also includes an interactive Streamlit dashboard for transaction-level fraud probability scoring through CSV uploads.

## 🎯 Project Objectives

- Identify potentially fraudulent banking transactions.
- Handle highly imbalanced transaction data.
- Perform advanced feature engineering and preprocessing.
- Compare multiple machine learning algorithms.
- Apply cross-validation and hyperparameter tuning.
- Evaluate models using precision, recall, F1-score, ROC-AUC, and PR-AUC.
- Analyze classification thresholds.
- Explain model predictions using SHAP.
- Translate machine learning results into business recommendations.

## 📊 Dataset

**Dataset:** IEEE-CIS Fraud Detection

**Source:** [Kaggle – IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data)

- Training transactions: 590,540
- Fraudulent transactions: 20,663
- Fraud percentage: Approximately 3.5%

The dataset contains transaction-level and identity-related information.

*Dataset files are not included in this repository. Download them from Kaggle.*

## ⚙️ Machine Learning Workflow

1. Data Loading and Exploratory Data Analysis
2. Data Cleaning and Missing Value Treatment
3. Feature Engineering
4. Data Preprocessing and Encoding
5. Model Training
6. Cross-Validation and Hyperparameter Tuning
7. Model Evaluation and Threshold Optimization
8. Explainable AI using SHAP
9. Final Model Selection and Business Recommendations
10. Interactive Streamlit Dashboard

## 🤖 Models Implemented

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- Tuned Random Forest
- Tuned XGBoost

**Selected Model: Baseline XGBoost**

Baseline XGBoost achieved the highest PR-AUC among the evaluated candidates at the reported default classification threshold.

## 📈 Model Performance

| Metric | Score |
|---|---:|
| Precision | 0.219446 |
| Recall | 0.805468 |
| F1 Score | 0.344920 |
| ROC-AUC | 0.926386 |
| PR-AUC | 0.620484 |

### Business Impact

Based on the project's existing evaluation results:

| Business Metric | Result |
|---|---:|
| Test Transactions | 118,108 |
| Fraud Cases Detected | 3,329 |
| Fraud Cases Missed | 804 |
| Legitimate Transactions Flagged | 11,841 |
| Fraud Detection Rate | 80.55% |
| False Alert Rate among Legitimate Transactions | 10.39% |

The selected model demonstrates strong fraud detection recall, while the precision and false alert rate highlight the importance of balancing fraud detection with investigation costs.

## 🔍 Explainable AI — SHAP

SHAP (SHapley Additive exPlanations) is used to understand how individual features influence model predictions.

The explainability analysis includes:

- Global feature importance
- SHAP summary analysis
- Individual prediction explanations
- Fraud versus legitimate transaction feature comparisons

## 🖥️ Interactive Dashboard

The project includes a Streamlit application with four sections:

- **Overview:** Project summary and business impact.
- **Fraud Prediction:** Upload transaction CSV files and generate fraud probability scores.
- **Model Performance:** Compare machine learning models and evaluation metrics.
- **Explainable AI:** Explore SHAP feature importance reports.

The prediction workflow applies the saved frequency mappings and preprocessing pipeline before generating XGBoost probability scores.

These scores are risk indicators, not confirmed fraud decisions.

## 🏗️ Project Structure

```text
FraudGuard-AI/
│
├── app/
│   ├── app.py
│   ├── inspect_model.py
│   └── test_preprocessing.py
│
├── notebooks/
│   ├── 01_Banking_Fraud_Detection.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Preprocessing_and_Encoding.ipynb
│   ├── 05_Model_Training.ipynb
│   ├── 06_Cross_Validation_and_Tuning.ipynb
│   ├── 07_Model_Evaluation_and_SHAP.ipynb
│   ├── 08_Explainable_AI_SHAP.ipynb
│   └── 09_Final_Model_Selection_and_Business_Recommendations.ipynb
│
├── data/
│   ├── fraud_preprocessor.pkl
│   └── frequency_maps.pkl
│
├── models/
│   └── fraudguard_final_model.pkl
│
├── reports/
│   ├── all_models_comparison.csv
│   ├── final_model_metrics.csv
│   ├── final_model_ranking.csv
│   ├── business_impact_analysis.csv
│   ├── business_recommendations.csv
│   ├── shap_feature_importance.csv
│   └── shap_fraud_vs_legitimate.csv
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Jupyter Notebook
- Streamlit

## 🚀 Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/darshanchougule79/FraudGuard-AI.git
cd FraudGuard-AI
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the dashboard

```bash
streamlit run app/app.py
```

### 4. Make predictions

Open the dashboard, navigate to Fraud Prediction, upload a CSV containing the required engineered features, and generate fraud probability scores.

**Note:** The trained model and preprocessing artifacts must be present in their expected directories. The original Kaggle dataset is not included.

## ⚠️ Important Limitations

- The competition test dataset does not contain ground-truth fraud labels.
- Reported metrics refer to the project's existing evaluation process and split.
- Model probabilities are not guaranteed fraud determinations.
- Classification thresholds should reflect operational costs and investigation capacity.
- The model is a decision-support tool and should not replace human investigation.

## 🔮 Future Enhancements

- Real-time transaction risk scoring
- Model monitoring and data drift detection
- Production API integration
- Advanced fraud investigation workflows
- Improved deployment and model explainability

## 👨‍💻 Author

**Darshan Chougule**

Machine Learning / Data Science Professional

- LinkedIn: [Darshan Chougule](https://linkedin.com/in/darshan-chougule)
- GitHub: [darshanchougule79](https://github.com/darshanchougule79)

**Project:** FraudGuard AI — Banking Fraud Detection

---

*Developed as an end-to-end Machine Learning portfolio project.*
