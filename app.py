import streamlit as st
import numpy as np
import joblib


# Load pipeline and metadata
model = joblib.load('wine_pipeline.pkl')
target_names = joblib.load('wine_target_names.pkl')
feature_names = joblib.load('wine_feature_names.pkl')


st.title("🍷 Wine Class Predictor")


st.write("Enter the 13 chemical features:")


# Create inputs for all features
inputs = []
for feat in feature_names:
    val = st.number_input(f"{feat}", value=0.0)
    inputs.append(val)


# Convert to array
user_data = np.array(inputs).reshape(1, -1)


if st.button("Predict Wine Class"):
    pred = model.predict(user_data)[0]
    probs = model.predict_proba(user_data)[0]


    st.subheader(f"Predicted Class: {target_names[pred]}")
    st.write("Prediction Probabilities:")
    for cls_name, prob in zip(target_names, probs):
        st.write(f"{cls_name}: {prob:.2f}")
