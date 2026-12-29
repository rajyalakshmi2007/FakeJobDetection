
import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download English stopwords
nltk.download("stopwords")

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_dataset.csv")

print("Cleaned Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Initialize stopwords and stemmer
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Text preprocessing function
def preprocess_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove special characters and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    words = text.split()

    # Remove stopwords and apply stemming
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# Select important text columns
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

# Combine job information
df["combined_text"] = df[text_columns].fillna("").astype(str).agg(" ".join, axis=1)

# Apply text preprocessing
df["cleaned_text"] = df["combined_text"].apply(preprocess_text)

# Display original text
print("\nOriginal Job Text:")
print(df["combined_text"].iloc[0][:300])

# Display cleaned text
print("\nPreprocessed Job Text:")
print(df["cleaned_text"].iloc[0][:300])

# Save preprocessed dataset
df.to_csv("dataset/preprocessed_dataset.csv", index=False)

print("\nText Preprocessing Completed Successfully!")
print("Preprocessed Dataset Saved Successfully!")
print("Final Dataset Shape:", df.shape)
