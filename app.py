"""Simple Streamlit interface for the trained churn model."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
FEATURES_PATH = ROOT / "models" / "feature_columns.joblib"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊")
st.title("Customer Churn Prediction")
st.write("Enter customer details to estimate the probability of churn.")

if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
    st.error("Model files not found. Run `python customer_churn.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURES_PATH)

# Inputs are based on the Telco Customer Churn dataset.
defaults = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 840.0
}

with st.form("customer_form"):
    values = {}
    for column in feature_columns:
        default = defaults.get(column, None)
        if column == "SeniorCitizen":
            values[column] = st.selectbox(column, [0, 1], index=0)
        elif column == "tenure":
            values[column] = st.slider(column, 0, 72, int(default or 12))
        elif column in ("MonthlyCharges", "TotalCharges"):
            values[column] = st.number_input(
                column, min_value=0.0, value=float(default or 0.0)
            )
        elif default is not None:
            options = {
                "gender": ["Female", "Male"],
                "Partner": ["Yes", "No"],
                "Dependents": ["Yes", "No"],
                "PhoneService": ["Yes", "No"],
                "MultipleLines": ["No", "Yes", "No phone service"],
                "InternetService": ["DSL", "Fiber optic", "No"],
                "OnlineSecurity": ["No", "Yes", "No internet service"],
                "OnlineBackup": ["No", "Yes", "No internet service"],
                "DeviceProtection": ["No", "Yes", "No internet service"],
                "TechSupport": ["No", "Yes", "No internet service"],
                "StreamingTV": ["No", "Yes", "No internet service"],
                "StreamingMovies": ["No", "Yes", "No internet service"],
                "Contract": ["Month-to-month", "One year", "Two year"],
                "PaperlessBilling": ["Yes", "No"],
                "PaymentMethod": [
                    "Electronic check", "Mailed check",
                    "Bank transfer (automatic)", "Credit card (automatic)"
                ]
            }
            choices = options.get(column, [default])
            values[column] = st.selectbox(column, choices)
        else:
            values[column] = st.text_input(column, value="")

    submitted = st.form_submit_button("Predict churn")

if submitted:
    input_df = pd.DataFrame([values], columns=feature_columns)
    probability = float(model.predict_proba(input_df)[0, 1])
    prediction = int(probability >= 0.5)

    st.subheader("Prediction")
    if prediction == 1:
        st.warning("The model predicts that this customer may churn.")
    else:
        st.success("The model predicts that this customer may stay.")
    st.metric("Estimated churn probability", f"{probability:.1%}")
    st.caption("This is a model estimate, not a guarantee.")
