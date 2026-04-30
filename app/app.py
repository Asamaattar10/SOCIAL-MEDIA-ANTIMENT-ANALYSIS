import streamlit as st
import joblib

model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

st.title("Sentiment Analysis Dashboard")

text = st.text_area("Enter text")

if st.button("Analyze"):
    vec = vectorizer.transform([text])
    result = model.predict(vec)[0]
    st.success(f"Sentiment: {result}")