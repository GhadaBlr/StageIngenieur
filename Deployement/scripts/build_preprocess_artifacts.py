# scripts/build_preprocess_artifacts.py
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Telco_customer_churn.csv"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Loading data from:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

# Drop the columns you removed in your notebook
drop_cols = ["CustomerID", "Count", "Lat Long", "Zip Code", "Churn Label", "Churn Reason"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

# Convert Total Charges to numeric and fill missing
if "Total Charges" in df.columns:
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")

# Fill numeric with median
for col in df.select_dtypes(include=["float64", "int64"]).columns:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical with mode
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# Identify categorical columns
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
binary_cols = [c for c in cat_cols if df[c].nunique() == 2]
multi_cat_cols = [c for c in cat_cols if c not in binary_cols]

encoders = {}
# Fit label encoders for binary columns
for c in binary_cols:
    le = LabelEncoder()
    df[c] = le.fit_transform(df[c].astype(str))
    encoders[c] = le

# One-hot for multi-category to compute final feature names
df_dummies = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)

# Remove target
target_col = "Churn Value"
feature_cols = [c for c in df_dummies.columns if c != target_col]

# Save
with open(MODEL_DIR / "feature_names.json", "w") as f:
    json.dump(feature_cols, f)
joblib.dump(encoders, MODEL_DIR / "encoders.pkl")

print("Saved artifacts to:", MODEL_DIR)
print("Features count:", len(feature_cols))
