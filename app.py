
import streamlit as st
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

# Load trained model
MODEL_PATH = "model/fake_news_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Please run train_model.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# Website heading
st.title("📰 Fake News Detection System")

st.write(
    "Welcome! This application uses Machine Learning "
    "to classify news articles as Real or Fake."
)

st.divider()

# News input
st.subheader("Enter Your News")

news = st.text_area(
    "Paste your news article or headline below:",
    height=200,
    placeholder="Enter news text here..."
)

# Prediction button
if st.button("Check News", type="primary"):

    if news.strip() == "":
        st.warning("Please enter some news text.")

    else:
        prediction = model.predict([news])[0]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("REAL NEWS")
            st.write("The model classifies this news as REAL.")

        else:
            st.error("FAKE NEWS")
            st.write("The model classifies this news as FAKE.")

        st.caption(
            "Note: This is a machine learning prediction, "
            "not a verified fact-check. Always check reliable sources."
        )

st.divider()

st.caption("Fake News Detection | Machine Learning Project")
