import streamlit as st
import pandas as pd
import joblib

model = joblib.load("diabetes_model.pkl")

st.set_page_config(
    page_title="Diabetes Detection App",
    layout="centered"
)

st.title("Diabetes Detection App")
st.write("Enter patient details below:")

pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=120)
blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)

diabetes_pedigree = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0,
    max_value=3.0,
    value=0.5
)

age = st.number_input("Age", min_value=1, max_value=120, value=30)

if st.button("Predict Diabetes"):
    input_data = pd.DataFrame({
        "Pregnancies": [pregnancies],
        "Glucose": [glucose],
        "BloodPressure": [blood_pressure],
        "SkinThickness": [skin_thickness],
        "Insulin": [insulin],
        "BMI": [bmi],
        "DiabetesPedigreeFunction": [diabetes_pedigree],
        "Age": [age]
    })

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    risk_percentage = probability[0][1] * 100

    if prediction[0] == 1:
        st.error("Result: Diabetes risk detected")
        st.write(f"Risk Probability: {risk_percentage:.2f}%")
    else:
        st.success("Result: No diabetes risk detected")
        st.write(f"Risk Probability: {risk_percentage:.2f}%")

st.info("This app is for educational purposes only. It is not a medical diagnosis tool.")