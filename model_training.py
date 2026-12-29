
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load preprocessed dataset
df = pd.read_csv("dataset/preprocessed_dataset.csv")

print("Preprocessed Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Select input and output
X = df["cleaned_text"].fillna("")

y = df["fraudulent"].astype(str).str.strip().str.lower()

# Convert labels into numbers
y = y.map({"f": 0, "t": 1})

# Remove invalid labels if any
valid = y.notna()
X = X[valid]
y = y[valid].astype(int)

print("\nReal Jobs:", (y == 0).sum())
print("Fake Jobs:", (y == 1).sum())

# Convert text into numerical features
vectorizer = TfidfVectorizer(max_features=5000)

X_vectorized = vectorizer.fit_transform(X)

print("\nText Vectorization Completed!")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Train Machine Learning model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Real Job", "Fake Job"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model and vectorizer
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/fake_job_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("\nModel Saved Successfully!")
print("Vectorizer Saved Successfully!")
