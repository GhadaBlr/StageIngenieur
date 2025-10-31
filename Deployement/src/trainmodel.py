import pandas as pd
import numpy as np
import os, json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow
import mlflow.sklearn
import joblib

# 1. Load data
df = pd.read_csv("data/Telco_customer_churn.csv")
print("✅ Dataset loaded:", df.shape)

# 2. Clean data
df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
for col in df.select_dtypes(include=["float64", "int64"]).columns:
    df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

drop_cols = ["CustomerID", "Count", "Lat Long", "Zip Code", "Churn Label", "Churn Reason"]
df = df.drop(columns=drop_cols, errors="ignore")

# 3. Outlier capping
def cap_outliers(series):
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    return np.clip(series, lower, upper)

for col in df.select_dtypes(include=[np.number]).columns:
    df[col] = cap_outliers(df[col])

# 4. Encode categorical columns
cat_cols = df.select_dtypes(include=["object"]).columns
encoders = {}
for col in cat_cols:
    if df[col].nunique() == 2:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    else:
        df = pd.get_dummies(df, columns=[col], drop_first=True)

# 5. Detect target column
TARGET_COLUMN = None
for t in ["Churn Value", "Churn", "Exited"]:
    if t in df.columns:
        TARGET_COLUMN = t
        break

y = df[TARGET_COLUMN]
X = df.drop(columns=[TARGET_COLUMN], errors="ignore")

# 6. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 7. Initialize model
model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=42)

# 8. MLflow tracking (artifact logging only)
# Use local tracking URI
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("TelcoChurn_Experiment")

with mlflow.start_run(run_name="HistGradientBoosting_Run"):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Log parameters and metrics
    mlflow.log_param("model_type", "HistGradientBoostingClassifier")
    mlflow.log_param("max_iter", 200)
    mlflow.log_param("learning_rate", 0.1)
    mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric("precision", precision_score(y_test, y_pred))
    mlflow.log_metric("recall", recall_score(y_test, y_pred))
    mlflow.log_metric("f1_score", f1_score(y_test, y_pred))

    # Log model as artifact only (do NOT try to register)
    mlflow.sklearn.log_model(model, artifact_path="model_artifacts")

    print("✅ Model logged to MLflow successfully!")

# 9. Save model, encoders, and feature names locally
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/histgradientboosting_model.pkl")
joblib.dump(encoders, "model/encoders.pkl")
json.dump(list(X.columns), open("model/feature_names.json", "w"))
print("✅ Model + encoders + feature names saved locally.")
