# src/app/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List
import joblib
import pandas as pd
import os
import json

from src.app.preprocess import preprocess_data

import mlflow
import mlflow.sklearn
from elasticsearch import Elasticsearch
from datetime import datetime


app = FastAPI(title="Telco Churn Predictor")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.normpath(os.path.join(BASE_DIR, "../../model"))
MODEL_PATH = os.path.join(MODEL_DIR, "histgradientboosting_model.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_names.json")
ENCODER_PATH = os.path.join(MODEL_DIR, "encoders.pkl")


# --- Connect to Elasticsearch ---
es = Elasticsearch("http://localhost:9200")

def log_to_elasticsearch(index_name, log_data):
    """Send a document (dictionary) to Elasticsearch"""
    es.index(index=index_name, document=log_data)


# --- Load model and artifacts ---
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")

# Prefer the model's recorded feature names if available:
if hasattr(model, "feature_names_in_"):
    feature_names = list(model.feature_names_in_)
else:
    try:
        with open(FEATURES_PATH, "r") as f:
            feature_names = json.load(f)
    except Exception as e:
        raise RuntimeError("Model has no feature_names_in_ and feature_names.json not found.")

# Load encoders if present (optional)
encoders = {}
if os.path.exists(ENCODER_PATH):
    encoders = joblib.load(ENCODER_PATH)

class CustomerData(BaseModel):
    features: Dict[str, Any]

@app.get("/status")
def status():
    return {"status": "Telco churn API is running 🚀"}

@app.post("/predict")
def predict(data: CustomerData):
    try:
        # build a one-row DataFrame from incoming JSON (expected structure: {"features": {...}})
        df = pd.DataFrame([data.features])

        # optional: normalize column names (strip)
        df.columns = [c.strip() for c in df.columns]

        # preprocess -> returns DataFrame aligned with feature_names
        df_processed = preprocess_data(df, encoders, feature_names)

        # ensure ordering matches exactly
        df_processed = df_processed.reindex(columns=feature_names, fill_value=0)

        # predict
        pred = model.predict(df_processed)[0]
        prob = None
        if hasattr(model, "predict_proba"):
            # take probability of positive class
            prob = float(model.predict_proba(df_processed)[0][1])

        return {"churn": int(pred), "churn_probability": prob}

    except Exception as e:
        # return full error so you can debug in Postman; in production log and return generic message
        raise HTTPException(status_code=500, detail=str(e))
