import streamlit as st
import numpy as np
import pickle

# Load your trained model + scaler
model = pickle.load(open("logistic_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("❤️ Heart Disease Risk Predictor")
st.write("Enter patient info to estimate risk.")

# Input fields
age = st.number_input("Age", 18, 100, 50)
sex = st.selectbox("Sex (1=Male, 0=Female)", [0, 1])
cp = st.selectbox("Chest Pain Type (1–4)", [1, 2, 3, 4])
bp = st.number_input("Blood Pressure", 80, 200, 130)
chol = st.number_input("Cholesterol", 100, 600, 250)
fbs = st.selectbox("Fasting Blood Sugar > 120? (1=Yes, 0=No)", [0, 1])
ekg = st.selectbox("EKG Results (0–2)", [0, 1, 2])
max_hr = st.number_input("Max Heart Rate", 60, 220, 150)
angina = st.selectbox("Exercise Induced Angina? (1=Yes, 0=No)", [0, 1])
st_dep = st.number_input("ST Depression", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope of ST (1–3)", [1, 2, 3])
vessels = st.selectbox("Number of Vessels Fluro (0–3)", [0, 1, 2, 3])
thallium = st.selectbox("Thallium Test (3, 6, 7)", [3, 6, 7])

# Predict button
if st.button("Predict Risk"):
    features = np.array([
        age, sex, cp, bp, chol, fbs, ekg, max_hr, angina, st_dep, slope, vessels, thallium
    ]).reshape(1, -1)
    
    features_scaled = scaler.transform(features)
    
    prob = model.predict_proba(features_scaled)[0][1]

    st.write(f"### Probability of Heart Disease: **{prob:.2f}**")

    if prob < 0.3:
        st.success("Low Risk")
    elif prob < 0.6:
        st.warning("Moderate Risk")
    else:
        st.error("HIGH RISK—Consult a doctor")