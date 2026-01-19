import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load('model/breast_cancer_model.pkl')
scaler = joblib.load('model/scaler.pkl')

st.title("🎗️ Breast Cancer Prediction System")
st.warning("Educational purposes only. Not a medical tool.")

# Input fields for the 5 selected features
r_mean = st.number_input("Radius Mean", 5.0, 30.0, 14.0)
t_mean = st.number_input("Texture Mean", 5.0, 40.0, 19.0)
p_mean = st.number_input("Perimeter Mean", 40.0, 190.0, 90.0)
a_mean = st.number_input("Area Mean", 140.0, 2500.0, 650.0)
s_mean = st.number_input("Smoothness Mean", 0.05, 0.2, 0.1)

# In app.py
if st.button("Analyze Tumor"):
    # Ensure the values are in the exact same order as the 'selected_features' list above
    features = np.array([[r_mean, t_mean, p_mean, a_mean, s_mean]])
    
    # The scaler remembers that it was trained on 'mean radius', 'mean texture', etc.
    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)
    
    result = "Benign" if prediction[0] == 1 else "Malignant"
    st.success(f"Prediction: {result}")