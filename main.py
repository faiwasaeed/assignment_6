
import streamlit as st
import joblib

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

model = load_model()

st.title("SentimentScope App")

user_input = st.text_area("Enter your review:")

if st.button("Predict"):
    prediction = model.predict([user_input])[0]
    prob = model.predict_proba([user_input])[0]

    if prediction == 1:
        st.success(f"Positive 😊 ({max(prob)*100:.2f}%)")
    else:
        st.error(f"Negative 😞 ({max(prob)*100:.2f}%)")