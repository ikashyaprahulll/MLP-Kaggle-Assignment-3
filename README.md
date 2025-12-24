# Sentiment Analysis Project (IIT Madras Kaggle Assignment)

This project implements a sentiment analysis pipeline for movie reviews.

## Setup

1.  **Install Dependencies:**
    ```bash
    pip install pandas numpy scikit-learn joblib
    ```

2.  **Data Preparation:**
    *   Place your training data in `data/train.csv`.
    *   Place your test data in `data/test.csv`.
    *   **Note:** If you don't have the real data yet, you can generate dummy data by running:
        ```bash
        python src/make_dummy_data.py
        ```
    *   **Data Format:**
        *   `train.csv` should have columns: `reviewText` (the review content) and `sentiment` (the target label), and optionally `movieid`.
        *   `test.csv` should have columns: `reviewText` and `movieid`.

## Usage

1.  **Train the Model:**
    Run the training script to train the model on `data/train.csv` and save it to `models/sentiment_model.pkl`.
    ```bash
    python src/train.py
    ```

2.  **Generate Predictions:**
    Run the prediction script to load the trained model and generate predictions for `data/test.csv`. The output will be saved to `submission.csv`.
    ```bash
    python src/predict.py
    ```

## Files

*   `src/make_dummy_data.py`: Generates sample data for testing the pipeline.
*   `src/train.py`: Trains a TF-IDF + Logistic Regression model.
*   `src/predict.py`: Generates predictions using the trained model.
