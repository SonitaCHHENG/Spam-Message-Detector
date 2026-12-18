
import streamlit as st
import joblib
from pathlib import Path

# Load the trained model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "notebooks" / "char_svm_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Page settings
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

# Application title
st.title("📩 SMS Spam Detection")
st.write("Enter a message below to check whether it is Spam or Ham.")

# User input
message = st.text_area(
    "Enter your SMS message:",
    placeholder="Type your message here..."
)

# Prediction button
if st.button("Check Message"):
    if message.strip() == "":
        st.warning("Please enter a message first.")

    else:
        prediction = model.predict([message])[0]

        if prediction == "spam":
            st.error("⚠️ SPAM DETECTED!")
            st.write("This message may be unwanted or suspicious.")

        else:
            st.success("✅ HAM - Normal Message")
            st.write("This message is classified as a normal SMS.")
