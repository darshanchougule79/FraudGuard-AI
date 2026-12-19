# FraudGuard AI — Banking Fraud Detection

## Project Overview

FraudGuard AI is a machine learning project designed to identify potentially fraudulent banking transactions using transaction-level and identity-related data.

The project uses the IEEE-CIS Fraud Detection dataset and explores data preprocessing, feature engineering, imbalanced classification, model training, hyperparameter tuning, model evaluation and Explainable AI (SHAP).

## Project Objectives

- Identify potentially fraudulent transactions.
- Handle highly imbalanced transaction data.
- Compare multiple machine learning algorithms.
- Improve model evaluation through cross-validation and hyperparameter tuning.
- Optimize classification thresholds.
- Interpret model predictions using SHAP.
- Translate model results into practical banking recommendations.

## Dataset

**Dataset:** IEEE-CIS Fraud Detection

Source: https://www.kaggle.com/competitions/ieee-fraud-detection/data

The dataset contains transaction and identity information.

The training transaction dataset contains approximately 590,540 records.

Fraudulent transactions represent approximately 3.5% of the training data.

## Machine Learning Workflow

1. Data Loading and Exploratory Data Analysis
2. Data Cleaning
3. Feature Engineering
4. Data Preprocessing and Encoding
5. Model Training
6. Cross-Validation and Hyperparameter Tuning
7. Model Evaluation and Threshold Optimization
8. Explainable AI using SHAP
9. Final Model Selection and Business Recommendations

## Models Implemented

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- Tuned Random Forest
- Tuned XGBoost

**Selected model:** Baseline XGBoost

It achieved the highest PR-AUC among the evaluated models at the default classification threshold.

## Model Performance

| Metric | Score |
|---|---:|
| Precision | 0.219446 |
| Recall | 0.805468 |
| F1 Score | 0.344920 |
| ROC-AUC | 0.926386 |
| PR-AUC | 0.620484 |

### Business Impact

- Test transactions: 118,108
- Fraud cases detected: 3,329
- Fraud cases missed: 804
- Legitimate transactions flagged: 11,841
- Fraud detection rate: 80.55%
- False alert rate among legitimate transactions: 10.39%

## Explainable AI

SHAP (SHapley Additive exPlanations) was used to understand the influence of features on model predictions.

The analysis includes:
- Global feature importance
- SHAP summary plots
- Individual transaction explanations
- Fraud versus legitimate feature importance comparisons

## Project Structure

```text
FraudGuard_AI/
│
├── data/
├── models/
├── reports/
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
├── app/
├── README.md
├── requirements.txt
└── .gitignore
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Jupyter Notebook

## Important Limitations

- The competition test dataset does not contain ground-truth fraud labels.
- Model predictions are risk indicators and should support, not replace, human investigation.
- The reported evaluation results are from the project's existing test evaluation process.
- The selected classification threshold must reflect the bank's operational costs and investigation capacity.

## Future Enhancements

- Interactive Streamlit fraud detection dashboard
- Real-time transaction risk scoring
- Batch fraud prediction
- Model monitoring and drift detection
- Improved deployment and explainability workflows

## Author
## Author

**Darshan Chougule**

Aspiring Machine Learning / Data Science Professional

- LinkedIn: https://linkedin.com/in/darshan-chougule
- GitHub: https://github.com/darshanchougule79

**Project:** FraudGuard AI — Banking Fraud Detection

Machine Learning Project — Banking Fraud Detection