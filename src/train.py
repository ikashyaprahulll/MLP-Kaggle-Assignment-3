import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import os

def train():
    print("Loading data...")
    df = pd.read_csv('data/train.csv')

    # Preprocessing
    print("Preprocessing data...")
    df['reviewText'] = df['reviewText'].fillna('')

    X = df['reviewText']
    y = df['sentiment']

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Build pipeline
    print("Training model...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english')),
        ('clf', LogisticRegression(random_state=42))
    ])

    pipeline.fit(X_train, y_train)

    # Evaluate
    print("Evaluating model...")
    y_pred = pipeline.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    print(f"Validation Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred))

    # Train on full dataset
    print("Retraining on full dataset...")
    pipeline.fit(X, y)

    # Save artifacts
    print("Saving model...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(pipeline, 'models/sentiment_model.pkl')
    print("Model saved to models/sentiment_model.pkl")

if __name__ == '__main__':
    train()
