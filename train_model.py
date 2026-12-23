
import pandas as pd
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("dataset/news_dataset.csv")

# Combine title and article text
X = df["title"].fillna("") + " " + df["text"].fillna("")
y = df["label"].str.upper().str.strip()

# Create machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X, y)

# Create model folder
os.makedirs("model", exist_ok=True)

# Save trained model
joblib.dump(model, "model/fake_news_model.pkl")

print("Model trained successfully!")
print("Model saved as fake_news_model.pkl")
