import joblib
import pandas as pd
import streamlit as st
from text_utils import preprocess

st.set_page_config(page_title="Emotion Classifier", page_icon="🙂")
st.title("🙂 Emotion Classifier")
st.write("Enter a comment to classify its emotion.")

@st.cache_resource
def load_artifacts():
    return joblib.load("best_emotion_model.joblib"), joblib.load("vectorizer.joblib")

model, vectorizer = load_artifacts()
user_text = st.text_area("Enter text:", placeholder="Example: Thank you, this made my day!")

if st.button("Predict emotion"):
    cleaned = preprocess(user_text)
    if not cleaned:
        st.warning("Please enter some meaningful text first.")
    else:
        features = vectorizer.transform([cleaned])
        st.success(f"Emotion: {model.predict(features)[0]}")
        scores = pd.DataFrame({"Class": model.classes_,
                               "Probability": model.predict_proba(features)[0]})
        st.bar_chart(scores.set_index("Class"))

st.caption("Academic NLP project.")
