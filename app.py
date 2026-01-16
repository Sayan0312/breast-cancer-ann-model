import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Load model and scaler
model = load_model("models/breast_cancer_model.h5")
scaler = joblib.load("models/scaler.pkl")

st.title("Breast Cancer Classification")
st.write("Neural Network based Breast Cancer Prediction")

st.sidebar.header("Input Features")

FEATURE_NAMES = [
    "Mean Radius", "Mean Texture", "Mean Perimeter", "Mean Area",
    "Mean Smoothness", "Mean Compactness", "Mean Concavity",
    "Mean Concave Points", "Mean Symmetry", "Mean Fractal Dimension",
    "Radius Error", "Texture Error", "Perimeter Error", "Area Error",
    "Smoothness Error", "Compactness Error", "Concavity Error",
    "Concave Points Error", "Symmetry Error", "Fractal Dimension Error",
    "Worst Radius", "Worst Texture", "Worst Perimeter", "Worst Area",
    "Worst Smoothness", "Worst Compactness", "Worst Concavity",
    "Worst Concave Points", "Worst Symmetry", "Worst Fractal Dimension"
]

def user_input():
    features = []
    for name in FEATURE_NAMES:
        value = st.sidebar.number_input(
            name,
            min_value=0.0,
            step=0.01
        )
        features.append(value)
    return np.array(features).reshape(1, -1)

input_data = user_input()

if st.button("Predict"):
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)

    if prediction[0][0] > 0.5:
        st.success("🟢 Benign Tumor")
    else:
        st.error("🔴 Malignant Tumor")
