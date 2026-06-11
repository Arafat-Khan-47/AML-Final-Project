import streamlit as st
import pickle
import numpy as np
import re

# Load trained model and vectorizer
model = pickle.load(open("lr_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# Get feature names and coefficients
feature_names = tfidf.get_feature_names_out()
coefs = model.coef_[0]

# Top fake words
top_fake_indices = np.argsort(coefs)[-50:]
top_fake_words = set([feature_names[i] for i in top_fake_indices])

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# Highlight suspicious words
def highlight_text(text):
    words = text.split()
    highlighted = []

    for word in words:
        if word.lower() in top_fake_words:
            highlighted.append(f"<span style='color:red;font-weight:bold'>{word}</span>")
        else:
            highlighted.append(word)

    return " ".join(highlighted)

# UI
st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("📰 Fake News Headline Detector")
st.markdown("Enter a news headline to check if it is **REAL or FAKE**")

headline = st.text_input("Enter headline:")

if st.button("Predict"):
    if headline.strip() == "":
        st.warning("Please enter a headline")
    else:
        clean = preprocess(headline)
        vec = tfidf.transform([clean])

        prob = model.predict_proba(vec)[0][1]
        pred = model.predict(vec)[0]

        # Output
        if pred == 1:
            st.error(f"🚨 FAKE News (Confidence: {prob:.2f})")
        else:
            st.success(f"✅ REAL News (Confidence: {1-prob:.2f})")

        # Highlighted text
        st.markdown("### 🔍 Suspicious Words Highlighted:")
        highlighted = highlight_text(clean)
        st.markdown(highlighted, unsafe_allow_html=True)

# Disclaimer
st.markdown("---")
st.info("⚠️ This tool is not 100% accurate. Always verify news from trusted sources.")