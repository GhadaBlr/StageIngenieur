# Telco Customer Churn - Training + Save Model & Artifacts

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import joblib
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# -------------------------------------------------------------------
# 1. Load data
# -------------------------------------------------------------------
df = pd.read_csv("Deployement/data/Telco_customer_churn.csv")
print("Shape:", df.shape)
print(df.head())

# -------------------------------------------------------------------
# 2. Data cleaning
# -------------------------------------------------------------------
# Convert Total Charges to numeric
df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")

# Fill missing numeric with median
for col in df.select_dtypes(include=["float64", "int64"]).columns:
    df[col] = df[col].fillna(df[col].median())

# Fill missing categorical with mode
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# Drop identifier/unnecessary columns
drop_cols = ["CustomerID", "Count", "Lat Long", "Zip Code", "Churn Label", "Churn Reason"]
df = df.drop(columns=drop_cols, errors="ignore")

# -------------------------------------------------------------------
# 3. Handle outliers (optional: using IQR capping)
# -------------------------------------------------------------------
def cap_outliers(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return np.where(series < lower, lower, np.where(series > upper, upper, series))

for col in df.select_dtypes(include=[np.number]).columns:
    df[col] = cap_outliers(df[col])

# -------------------------------------------------------------------
# 4. Encoding categorical features
# -------------------------------------------------------------------
cat_cols = df.select_dtypes(include=["object"]).columns
binary_cols = []
encoders = {}

for col in cat_cols:
    if df[col].nunique() == 2:
        # Binary column -> LabelEncoder
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        binary_cols.append(col)
        encoders[col] = le
    else:
        # Multi-class -> One-hot encoding
        df = pd.get_dummies(df, columns=[col], drop_first=True)

# -------------------------------------------------------------------
# 5. Split features and target
# -------------------------------------------------------------------
y = df["Churn Value"]
X = df.drop(columns=["Churn Value"], errors="ignore")

print("X shape:", X.shape)
print("y shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------------------------------------------
# 6. Train HistGradientBoosting model
# -------------------------------------------------------------------
hgb_clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=42)
hgb_clf.fit(X_train, y_train)

y_pred = hgb_clf.predict(X_test)

print("HistGradientBoosting Results:")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------------------------------------------------
# 7. Save model + artifacts
# -------------------------------------------------------------------
os.makedirs("model", exist_ok=True)

# Save model
joblib.dump(hgb_clf, "model/histgradientboosting_model.pkl")
print("✅ Model saved to model/histgradientboosting_model.pkl")

# Save feature names (must be final encoded columns!)
feature_names = list(X.columns)
with open("model/feature_names.json", "w") as f:
    json.dump(feature_names, f)
print("✅ Feature names saved to model/feature_names.json")

# Save binary encoders
joblib.dump(encoders, "model/encoders.pkl")
print("✅ Encoders saved to model/encoders.pkl")

# Optional: save final dataset after preprocessing
df.to_csv("data_FINALE.csv", index=False)
print("✅ Final dataset saved to data_FINALE.csv")
