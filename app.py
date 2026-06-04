import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load Model
model = joblib.load("car_price_model.pkl")
fuel_encoder = joblib.load("fuel_encoder.pkl")
trans_encoder = joblib.load("trans_encoder.pkl")

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Used Car Price Prediction Dashboard")

st.markdown("Enter the car details below.")

# Sidebar Inputs
year = st.sidebar.number_input(
    "Manufacturing Year",
    min_value=2000,
    max_value=2026,
    value=2018
)

present_price = st.sidebar.number_input(
    "Current Showroom Price (Lakhs)",
    min_value=0.0,
    value=5.0
)

kms_driven = st.sidebar.number_input(
    "Kilometers Driven",
    min_value=0,
    value=50000
)

fuel = st.sidebar.selectbox(
    "Fuel Type",
    fuel_encoder.classes_
)

transmission = st.sidebar.selectbox(
    "Transmission",
    trans_encoder.classes_
)

owner = st.sidebar.selectbox(
    "Previous Owners",
    [0,1,2,3]
)

# Encoding
fuel_encoded = fuel_encoder.transform([fuel])[0]
trans_encoded = trans_encoder.transform([transmission])[0]

# Prediction
input_data = pd.DataFrame({
    'Year':[year],
    'Present_Price':[present_price],
    'Kms_Driven':[kms_driven],
    'Fuel_Type':[fuel_encoded],
    'Transmission':[trans_encoded],
    'Owner':[owner]
})

prediction = model.predict(input_data)[0]

# Output
st.subheader("Predicted Selling Price")

st.success(f"₹ {prediction:.2f} Lakhs")

# Feature Importance Chart
importance = model.feature_importances_

fig, ax = plt.subplots(figsize=(8,5))

ax.barh(
    ['Year','Present_Price',
     'Kms_Driven','Fuel_Type',
     'Transmission','Owner'],
    importance
)

ax.set_title("Feature Importance")

st.pyplot(fig)

# Prediction Gauge
chart_data = pd.DataFrame({
    "Category":["Predicted Price"],
    "Price":[prediction]
})

st.bar_chart(chart_data.set_index("Category"))