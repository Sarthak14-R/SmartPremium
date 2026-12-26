"""SmartPremium - Streamlit app that predicts an insurance premium in real time."""
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import smartpremium_features  # noqa: F401  (needed so the saved pipeline can be loaded)

MODEL_PATH = Path(__file__).parent / "smartpremium_model.joblib"

st.set_page_config(page_title="SmartPremium", page_icon="💰", layout="wide")


@st.cache_resource          # load the model ONCE, not on every click
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("💰 SmartPremium: Insurance Premium Estimator")
st.write("Enter the customer's details and click **Predict premium**. "
         "Tick *Not provided* when a detail is unknown; the model was trained on "
         "real-world data where many details are missing, and it uses that too.")

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Personal")
        age = st.number_input("Age", 18, 64, 35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital = st.selectbox("Marital Status",
                               ["Single", "Married", "Divorced", "Not provided"])
        dependents = st.number_input("Number of Dependents", 0, 4, 1)
        dependents_na = st.checkbox("Dependents not provided")
        education = st.selectbox("Education Level",
                                 ["High School", "Bachelor's", "Master's", "PhD"])
        occupation = st.selectbox("Occupation",
                                  ["Employed", "Self-Employed", "Unemployed", "Not provided"])

    with col2:
        st.subheader("💵 Financial & health")
        income = st.number_input("Annual Income", 1, 150_000, 25_000, step=1_000)
        income_na = st.checkbox("Income not provided")
        credit = st.number_input("Credit Score", 300, 849, 600)
        credit_na = st.checkbox("Credit score not provided")
        health = st.slider("Health Score", 2.0, 59.0, 25.0)
        health_na = st.checkbox("Health score not provided")
        smoking = st.radio("Smoker?", ["No", "Yes"], horizontal=True)
        exercise = st.selectbox("Exercise Frequency", ["Daily", "Weekly", "Monthly", "Rarely"])

    with col3:
        st.subheader("📄 Policy")
        policy_type = st.selectbox("Policy Type", ["Basic", "Comprehensive", "Premium"])
        start_date = st.date_input("Policy Start Date", date(2023, 1, 1),
                                   min_value=date(2019, 1, 1), max_value=date.today())
        duration = st.number_input("Insurance Duration (years)", 1, 9, 3)
        claims = st.number_input("Previous Claims", 0, 9, 0)
        claims_na = st.checkbox("Claim history not provided")
        vehicle_age = st.number_input("Vehicle Age (years)", 0, 19, 5)
        location = st.selectbox("Location", ["Urban", "Suburban", "Rural"])
        property_type = st.selectbox("Property Type", ["House", "Apartment", "Condo"])
        feedback = st.selectbox("Customer Feedback", ["Good", "Average", "Poor", "Not provided"])

    submitted = st.form_submit_button("🔮 Predict premium", use_container_width=True)

if submitted:
    # Build ONE row with exactly the same 19 raw columns the model was trained on.
    # "Not provided" -> NaN, so the pipeline creates the same missing flags as in training.
    customer = pd.DataFrame([{
        "Age": float(age),
        "Gender": gender,
        "Annual Income": np.nan if income_na else float(income),
        "Marital Status": np.nan if marital == "Not provided" else marital,
        "Number of Dependents": np.nan if dependents_na else float(dependents),
        "Education Level": education,
        "Occupation": np.nan if occupation == "Not provided" else occupation,
        "Health Score": np.nan if health_na else float(health),
        "Location": location,
        "Policy Type": policy_type,
        "Previous Claims": np.nan if claims_na else float(claims),
        "Vehicle Age": float(vehicle_age),
        "Credit Score": np.nan if credit_na else float(credit),
        "Insurance Duration": float(duration),
        "Policy Start Date": start_date.strftime("%Y-%m-%d %H:%M:%S"),
        "Customer Feedback": np.nan if feedback == "Not provided" else feedback,
        "Smoking Status": smoking,
        "Exercise Frequency": exercise,
        "Property Type": property_type,
    }])

    premium = float(model.predict(customer)[0])

    st.success("Prediction complete")
    st.metric("Estimated annual premium", f"₹ {premium:,.2f}")
    st.caption("This is a model estimate. On unseen customers the model's average "
               "error is around ₹620, so treat it as a guide, not a final quote.")

    with st.expander("See the data sent to the model"):
        st.dataframe(customer.T.rename(columns={0: "value"}).astype(str))
