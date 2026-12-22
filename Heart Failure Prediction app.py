import streamlit as st
import pandas as pd
import joblib

# 1. Load your saved files
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.title("Heart Disease Risk Predictor")
st.write("Enter the patient details below and click Predict.")

# 2. Collect the 11 patient inputs
age = st.number_input("Age", min_value=1, max_value=120, value=50)
sex = st.selectbox("Sex", ["M", "F"])
chest_pain = st.selectbox("Chest Pain Type", ["ASY", "ATA", "NAP", "TA"])
resting_bp = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=130)
cholesterol = st.number_input("Cholesterol", min_value=50, max_value=600, value=220)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl? (1 = Yes, 0 = No)", [0, 1])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.number_input("Max Heart Rate", min_value=50, max_value=220, value=140)
exercise_angina = st.selectbox("Exercise-Induced Angina (Chest Pain)", ["N", "Y"])
oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=-3.0, max_value=7.0, value=0.0, step=0.1)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# 3. Predict when the button is clicked
if st.button("Predict Heart Disease Risk"):
    # Match the exact 0/1 columns created by pd.get_dummies(df, drop_first=True)
    input_data = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_M": 1 if sex == "M" else 0,
        "ChestPainType_ATA": 1 if chest_pain == "ATA" else 0,
        "ChestPainType_NAP": 1 if chest_pain == "NAP" else 0,
        "ChestPainType_TA": 1 if chest_pain == "TA" else 0,
        "RestingECG_Normal": 1 if resting_ecg == "Normal" else 0,
        "RestingECG_ST": 1 if resting_ecg == "ST" else 0,
        "ExerciseAngina_Y": 1 if exercise_angina == "Y" else 0,
        "ST_Slope_Flat": 1 if st_slope == "Flat" else 0,
        "ST_Slope_Up": 1 if st_slope == "Up" else 0,
    }

    # Put into a 1-row table in the exact training order, then scale
    input_df = pd.DataFrame([input_data])[columns]
    input_scaled = scaler.transform(input_df)

    # Get prediction and risk percentage
    prediction = model.predict(input_scaled)[0]
    risk_percent = model.predict_proba(input_scaled)[0][1] * 100

    # Show the result
    if prediction == 1:
        st.error(f"High Risk of Heart Disease ({risk_percent:.1f}% probability)")
    else:
        st.success(f"Low Risk of Heart Disease ({risk_percent:.1f}% probability)")