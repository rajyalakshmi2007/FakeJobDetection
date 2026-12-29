
import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download English stopwords for Streamlit Cloud
nltk.download("stopwords", quiet=True)

# Load trained model
model = joblib.load("model/fake_job_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

# Initialize text preprocessing
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# Application title
st.set_page_config(
    page_title="Fake Job Detection",
    page_icon="🔍"
)

st.title("🔍 Fake Job Detection System")

st.write(
    "Check whether a job posting is potentially fake or real "
    "using Machine Learning."
)

st.divider()

# User input
job_title = st.text_input("Enter Job Title")

company_profile = st.text_area("Enter Company Profile")

job_description = st.text_area("Enter Job Description")

requirements = st.text_area("Enter Job Requirements")

benefits = st.text_area("Enter Job Benefits")

# Prediction button
if st.button("Check Job"):

    if not job_title.strip() or not job_description.strip():
        st.warning("Please enter Job Title and Job Description.")

    else:
        combined_text = (
            job_title + " " +
            company_profile + " " +
            job_description + " " +
            requirements + " " +
            benefits
        )

        cleaned_text = preprocess_text(combined_text)

        vectorized_text = vectorizer.transform([cleaned_text])

        prediction = model.predict(vectorized_text)[0]

        probability = model.predict_proba(vectorized_text)[0]

        if prediction == 1:

            st.error("⚠️ FAKE JOB DETECTED")

            st.write(
                "This job posting is classified as potentially fraudulent."
            )

        else:

            st.success("✅ LIKELY REAL JOB")

            st.write(
                "This job posting is classified as non-fraudulent."
            )

        st.write(
            "Model prediction confidence: "
            f"{probability[prediction] * 100:.2f}%"
        )

        st.info(
            "Please verify the employer and job details independently. "
            "This prediction is not a guarantee."
        )
