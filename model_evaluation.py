
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Load dataset
df = pd.read_csv("dataset/preprocessed_dataset.csv")

# Load trained model and vectorizer
model = joblib.load("model/fake_job_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

print("Model and Vectorizer Loaded Successfully!")

# Prepare data
X = df["cleaned_text"].fillna("")
y = df["fraudulent"].astype(str).str.strip().str.lower()
y = y.map({"f": 0, "t": 1})

valid = y.notna()
X = X[valid]
y = y[valid].astype(int)

# Convert text into numerical features
X_vectorized = vectorizer.transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Predict
y_pred = model.predict(X_test)

# Display classification report
print("\nModel Evaluation Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Real Job", "Fake Job"]
))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Visualize confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Real Job", "Fake Job"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("Fake Job Detection - Confusion Matrix")
plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.show()

print("\nModel Evaluation Completed Successfully!")
