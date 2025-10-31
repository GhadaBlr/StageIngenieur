# src/evaluatemodel.py
import pandas as pd
import joblib, json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

# ---------- Load data & model ----------
df = pd.read_csv("data/data_cleaned.csv")
model = joblib.load("model/histgradientboosting_model.pkl")
features = json.load(open("model/feature_names.json"))
encoders = joblib.load("model/encoders.pkl")

# ---------- Prepare data ----------
y = df["Churn Value"]
X = df[features]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ---------- Evaluate ----------
y_pred = model.predict(X_test)
print("✅ Evaluation on test split:")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
