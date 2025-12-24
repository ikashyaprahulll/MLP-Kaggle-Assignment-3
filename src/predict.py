import pandas as pd
import joblib
import os

def predict():
    model_path = 'models/sentiment_model.pkl'
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Please run src/train.py first.")
        return

    print("Loading model...")
    pipeline = joblib.load(model_path)

    print("Loading test data...")
    df_test = pd.read_csv('data/test.csv')

    # Preprocessing
    df_test['reviewText'] = df_test['reviewText'].fillna('')

    print("Generating predictions...")
    predictions = pipeline.predict(df_test['reviewText'])

    # Save submission
    # Assuming submission format needs movieid and sentiment (or just id and label)
    # We will use the format: movieid, sentiment

    submission = pd.DataFrame({
        'movieid': df_test['movieid'],
        'sentiment': predictions
    })

    output_path = 'submission.csv'
    submission.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")

if __name__ == '__main__':
    predict()
