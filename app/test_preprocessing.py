
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

model = joblib.load(MODEL_DIR / "xgboost.pkl")
preprocessor = joblib.load(DATA_DIR / "fraud_preprocessor.pkl")
frequency_maps = joblib.load(DATA_DIR / "frequency_maps.pkl")

data = pd.read_parquet(
    DATA_DIR / "train_feature_engineered.parquet"
)

X = data.drop(columns=["isFraud", "TransactionID"])

X_sample = X.head(5).copy()

print("STEP 1: RAW DATA")
print("Shape:", X_sample.shape)

print("\nSTEP 2: FREQUENCY ENCODING")

for column, mapping in frequency_maps.items():
    if column in X_sample.columns:
        X_sample[column] = (
            X_sample[column]
            .fillna("__MISSING__")
            .map(mapping)
            .fillna(0)
        )

print("Frequency encoding completed.")

print("\nSTEP 3: NUMERICAL INFINITY HANDLING")

X_sample = X_sample.replace(
    [np.inf, -np.inf],
    np.nan
)

print("Infinity handling completed.")

print("\nSTEP 4: PREPROCESSING")

X_processed = preprocessor.transform(X_sample)

print("Processed shape:", X_processed.shape)

print("\nSTEP 5: FEATURE COUNT VALIDATION")

print("Expected:", model.n_features_in_)
print("Actual:", X_processed.shape[1])

assert X_processed.shape[1] == model.n_features_in_

print("\nSTEP 6: MODEL PREDICTION")

probabilities = model.predict_proba(X_processed)[:, 1]

for index, probability in enumerate(probabilities):
    print(
        f"Transaction {index + 1}: "
        f"Fraud probability = {probability:.4f}"
    )

print("\nSUCCESS: COMPLETE PIPELINE WORKS")
