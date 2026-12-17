"""Streamlit UI for bank fraud detection (Streamlit Community Cloud)."""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bank Fraud Detection", page_icon="🏦")


@st.cache_resource
def load_model():
    artifact = joblib.load("model.pkl")
    return artifact["model"], artifact["features"]


model, FEATURES = load_model()

st.title("🏦 Bank Fraud Detection")
st.write("Enter transaction details and the model will estimate the fraud probability.")

col1, col2 = st.columns(2)
with col1:
    amount = st.number_input("Amount", min_value=0.0, value=950.0)
    hour = st.slider("Hour of day", 0, 23, 2)
    distance = st.number_input("Distance from home (km)", min_value=0.0, value=420.0)
    txn_24h = st.number_input("Transactions in last 24h", min_value=0, value=6)
with col2:
    account_age = st.number_input("Account age (days)", min_value=0, value=30)
    is_foreign = st.checkbox("Foreign transaction", value=True)
    is_online = st.checkbox("Online transaction", value=True)

if st.button("Check transaction", type="primary"):
    row = pd.DataFrame([{
        "amount": amount,
        "hour": hour,
        "distance_from_home_km": distance,
        "is_foreign": int(is_foreign),
        "txn_last_24h": txn_24h,
        "account_age_days": account_age,
        "is_online": int(is_online),
    }])[FEATURES]
    prob = float(model.predict_proba(row)[0][1])
    if prob >= 0.5:
        st.error(f"🚨 FRAUD  (probability {prob:.1%})")
    else:
        st.success(f"✅ NOT FRAUD  (probability {prob:.1%})")
    st.progress(min(prob, 1.0))
