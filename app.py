import streamlit as st
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


# Page configuration
st.set_page_config(
    page_title="Spam and Ham Detection",
    page_icon="📩"
)

st.title("📩 Spam and Ham Message Detection")
st.write("Enter an SMS message to identify whether it is Spam or Ham.")


# Load dataset and train the model
@st.cache_resource
def train_model():

    df = pd.read_csv("spam.csv")

    # Data cleaning
    df = df.dropna(subset=["Category", "Message"])

    df["Category"] = df["Category"].str.lower().str.strip()
    df["Message"] = df["Message"].astype(str).str.strip()

    df = df.drop_duplicates()

    # NLP architecture
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),
        ("classifier", LinearSVC())
    ])

    # Train model
    model.fit(df["Message"], df["Category"])

    return model


model = train_model()

st.success("NLP Model is ready!")

# User input
message = st.text_area("Enter your SMS message:")

# Prediction
if st.button("Predict"):

    if message.strip():

        prediction = model.predict([message])[0]

        if prediction == "spam":
            st.error("⚠️ This is a SPAM message!")
        else:
            st.success("✅ This is a HAM message!")

    else:
        st.warning("Please enter a message!")
