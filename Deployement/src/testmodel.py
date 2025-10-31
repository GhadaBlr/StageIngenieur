# src/testmodel.py
import pandas as pd
import joblib, json
import sys

# ---------- Load model ----------
model = joblib.load("model/histgradientboosting_model.pkl")
features = json.load(open("model/feature_names.json"))
encoders = joblib.load("model/encoders.pkl")

# ---------- Input ----------
if len(sys.argv) > 1:
    input_file = sys.argv[1]
    df = pd.read_csv(input_file)
else:
    print("⚠ No file path provided, using data/data_cleaned.csv")
    df = pd.read_csv("data/data_cleaned.csv").sample(10)

# ---------- Select features ----------
X = df[features]

# ---------- Predict ----------
preds = model.predict(X)
df["Predicted_Churn"] = preds
print(df[["Predicted_Churn"] + features[:5]])  # show preview
df.to_csv("data/predictions.csv", index=False)
print("✅ Predictions saved to data/predictions.csv")
