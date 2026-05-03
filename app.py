import streamlit as st
import pickle
import re
import string

# Load bad words from file
with open("bad_words.txt", "r") as f:
    bad_words = [line.strip() for line in f]

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Clean function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    return text

st.title("💬 Chat Moderation System")

user_input = st.text_input("Enter your message:")

if st.button("Send"):
    if user_input:
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]

        # ✅ Rule-based override (using file)
        user_words = user_input.lower().split()
        if any(word in user_words for word in bad_words):
            prediction = 1

        # Display
        if prediction == 1:
            st.markdown(f"<p style='color:red'>🔴 {user_input}</p>", unsafe_allow_html=True)
        else:
            st.markdown(f"<p style='color:green'>🟢 {user_input}</p>", unsafe_allow_html=True)