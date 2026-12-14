
import streamlit as st
import joblib

# Load trained model and TF-IDF vectorizer
model = joblib.load("notebooks/svm_spam_model.pkl")
tfidf = joblib.load("notebooks/tfidf_vectorizer.pkl")

# Page settings
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩"
)

# Title
st.title("📩 SMS Spam Detection")
st.write("Check whether your SMS message is Spam or Ham.")

# User input
message = st.text_area("Enter your SMS message:")

# Predict button
if st.button("Check Message"):

    if message.strip() == "":
        st.warning("Please enter a message first.")

    else:
        # Convert message into TF-IDF
        message_tfidf = tfidf.transform([message])

        # Predict using SVM
        prediction = model.predict(message_tfidf)[0]

        if prediction == "spam":
            st.error("⚠️ This message is SPAM!")

        else:
            st.success("✅ This message is HAM (Normal Message).")