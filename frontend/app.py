import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.title("Iris Predictor")

sepal_length = st.number_input("Sepal length", 0.0, 10.0, 5.1)
sepal_width  = st.number_input("Sepal width", 0.0, 10.0, 3.5)
petal_length = st.number_input("Petal length", 0.0, 10.0, 1.4)
petal_width  = st.number_input("Petal width", 0.0, 10.0, 0.2)

if st.button("Predict"):
    payload = {"data": [sepal_length, sepal_width, petal_length, petal_width]}
    res = requests.post(f"{API_URL}/predict", json=payload)
    st.success(f"Prediction: {res.json()}")
