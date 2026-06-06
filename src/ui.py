import os
import streamlit as st
import requests

st.set_page_config(page_title="Twitter Sentiment Analysis")

st.title("Twitter Sentiment Analysis")

# Default for local development
API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000/predict"
)

text = st.text_area("Enter Text")

if st.button("Analyze Sentiment"):
    if text.strip():

        try:
            response = requests.post(
                API_URL,
                json={"text": text},
                timeout=30
            )

            result = response.json()

            st.success(
                f"Sentiment: {result['sentiment']}"
            )

            st.info(
                f"Confidence: {result['confidence']:.4f}"
            )

        except Exception as e:
            st.error(f"Error: {e}")

    else:
        st.warning("Please enter some text")