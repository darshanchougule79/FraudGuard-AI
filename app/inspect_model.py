
from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

model = joblib.load(MODEL_DIR / "fraudguard_final_model.pkl")
preprocessor = joblib.load(DATA_DIR / "fraud_preprocessor.pkl")
frequency_maps = joblib.load(DATA_DIR / "frequency_maps.pkl")

print("MODEL INSPECTION")
print("----------------")
print("Model type:", type(model).__name__)
print("Expected input features:", getattr(model, "n_features_in_", "Not available"))

if hasattr(model, "named_steps"):
    print("Pipeline steps:", list(model.named_steps.keys()))

print("\nPREPROCESSOR INSPECTION")
print("----------------------")
print("Preprocessor type:", type(preprocessor).__name__)

if hasattr(preprocessor, "transformers_"):
    for name, transformer, columns in preprocessor.transformers_:
        print(f"{name}: {len(columns)} input columns")

if hasattr(preprocessor, "get_feature_names_out"):
    try:
        feature_names = preprocessor.get_feature_names_out()
        print("Processed feature count:", len(feature_names))
        print("First 20 processed features:")
        print(feature_names[:20])
    except Exception as error:
        print("Feature names unavailable:", error)

print("\nFREQUENCY MAPS")
print("--------------")
print("Map columns:", list(frequency_maps.keys()))

print("\nTRAINING DATA FEATURES")
print("----------------------")
data_path = DATA_DIR / "train_feature_engineered.parquet"

if data_path.exists():
    data = pd.read_parquet(data_path)
    features = data.drop(columns=["isFraud", "TransactionID"])
    print("Training feature count:", features.shape[1])
    print("First 30 input columns:")
    print(features.columns[:30].tolist())

print("\nTHRESHOLD CONFIGURATION")
print("-----------------------")
threshold_path = MODEL_DIR / "fraudguard_threshold_config.pkl"

if threshold_path.exists():
    print(joblib.load(threshold_path))
else:
    print("No threshold configuration found.")

print("\nInspection completed.")
