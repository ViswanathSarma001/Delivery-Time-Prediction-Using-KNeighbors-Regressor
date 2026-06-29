import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Food Delivery Time Predictor", page_icon="🛵")

st.title("🛵 Food Delivery Time Predictor")
st.write("Enter the delivery details below to estimate the total delivery time in minutes.")

def load_model_components():
    with open('preprocessor.pkl', 'rb') as f:
        preprocessor = pickle.load(f)
    with open('delivery_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return preprocessor, model
try:
    preprocessor, model = load_model_components()
except FileNotFoundError:
    st.error("❌ Model files not found! Please run your training script (`train.py`) first to generate 'preprocessor.pkl' and 'delivery_model.pkl' files in this folder.")
    st.stop()

st.subheader("📋 Delivery Parameters")

col1, col2, col3 = st.columns(3)
with col1:
    distance = st.number_input("Distance (km)", min_value=0.1, max_value=50.0, value=5.0, step=0.1)
with col2:
    prep_time = st.number_input("Preparation Time (min)", min_value=1, max_value=120, value=15, step=1)
with col3:
    experience = st.number_input("Courier Experience (years)", min_value=0, max_value=40, value=2, step=1)

st.subheader("🌤️ Environmental & Logistical Conditions")
traffic = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
weather = st.selectbox("Weather Condition", ["Clear", "Rainy", "Windy", "Foggy", "Snowy"])
time_of_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])
vehicle = st.selectbox("Vehicle Type", ["Bike", "Scooter", "Car"])

# Updated DataFrame Mapping Schema (Age column removed)
input_data = pd.DataFrame([{
    'Distance_km': distance,
    'Preparation_Time_min': prep_time,
    'Courier_Experience_yrs': experience,
    'Traffic_Level': traffic,
    'Weather': weather,
    'Time_of_Day': time_of_day,
    'Vehicle_Type': vehicle
}])

if st.button("🔮 Estimate Delivery Time", type="primary"):
    transformed_inputs = preprocessor.transform(input_data)
    prediction = model.predict(transformed_inputs)
    st.success(f"### Estimated Delivery Time: **{prediction[0]:.1f} minutes**")
