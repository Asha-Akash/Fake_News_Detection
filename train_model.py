
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Load datasets
fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

# Step 2: Add labels
fake["label"] = 0
real["label"] = 1

# Step 3: Combine datasets
data = pd.concat([fake, real], ignore_index=True)

# Step 4: Prepare news text
data["text"] = data["title"].fillna("") + " " + data["text"].fillna("")
data = data.drop_duplicates(subset=["text"])
data = data[data["text"].str.strip() != ""]

X = data["text"]
y = data["label"]

# Step 5: Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 6: Create Machine Learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Step 7: Train the model
print("Training the model...")
model.fit(X_train, y_train)

# Step 8: Test the model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Step 9: Save the trained model
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/fake_news_model.pkl")

print("\nModel saved successfully!")
