"""
train_model.py

Trains a TF-IDF + Multinomial Naive Bayes classifier on cases.csv to predict
the legal case category (civil / criminal / consumer / family / labour / cyber).

Run this once before starting the Flask app:
    python train_model.py

This produces model.pkl, which app.py loads at runtime inside predict_case().
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

# ── 1. Load labelled dataset ────────────────────────────────
df = pd.read_csv("cases.csv")
print(f"Loaded {len(df)} labelled case descriptions")
print(df['category'].value_counts())

X = df['case_text']
y = df['category']

# ── 2. Train / test split ───────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 3. TF-IDF Vectorization ─────────────────────────────────
vectorizer = TfidfVectorizer(stop_words='english', max_features=2000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ── 4. Train Multinomial Naive Bayes ────────────────────────
clf = MultinomialNB(alpha=0.3)
clf.fit(X_train_vec, y_train)

# ── 5. Evaluate ──────────────────────────────────────────────
y_pred = clf.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ── 6. Save model + vectorizer together as model.pkl ───────
with open("model.pkl", "wb") as f:
    pickle.dump({"vectorizer": vectorizer, "classifier": clf}, f)

print("\nSaved trained model to model.pkl")
