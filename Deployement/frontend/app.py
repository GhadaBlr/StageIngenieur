import streamlit as st
import requests

st.title("Telco Churn Predictor")

API_URL = "http://api:8000/predict"  # utilise le service backend (nom docker)

gender = st.selectbox("Gender", ["Female", "Male"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure Months", min_value=0, max_value=200, value=12)
monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total = st.number_input("Total Charges", min_value=0.0, value=100.0)

if st.button("Predict"):
    payload = {
        "features": {
            "Gender": gender,
            "Senior Citizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "Tenure Months": tenure,
            "Monthly Charges": monthly,
            "Total Charges": total,
            "Phone Service": "Yes",
            "Paperless Billing": "Yes",
            "Internet Service": "Fiber optic",
            "Payment Method": "Electronic check"
        }
    }
    try:
        res = requests.post(API_URL, json=payload)
        res.raise_for_status()
        data = res.json()
        st.success(f"Churn: {data['churn']} — Probability: {data['churn_probability']:.4f}")
    except Exception as e:
        st.error(f"Error: {e}")
