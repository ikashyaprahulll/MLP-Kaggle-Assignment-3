import pandas as pd
import numpy as np
import os

def create_dummy_data():
    # Create train data
    train_data = {
        'movieid': ['m1', 'm2', 'm3', 'm4', 'm5'],
        'reviewText': [
            'This movie is great!',
            'I hated this movie, it was terrible.',
            'Average movie, not bad but not good.',
            'Absolutely fantastic acting and plot.',
            'Waste of time, do not watch.'
        ],
        'sentiment': ['POSITIVE', 'NEGATIVE', 'POSITIVE', 'POSITIVE', 'NEGATIVE']
    }
    df_train = pd.DataFrame(train_data)

    # Create test data
    test_data = {
        'movieid': ['m6', 'm7', 'm8'],
        'reviewText': [
            'I really enjoyed this one.',
            'Boring and slow.',
            'Best movie of the year!'
        ]
    }
    df_test = pd.DataFrame(test_data)

    os.makedirs('data', exist_ok=True)
    df_train.to_csv('data/train.csv', index=False)
    df_test.to_csv('data/test.csv', index=False)
    print("Dummy data created in data/train.csv and data/test.csv")

if __name__ == '__main__':
    create_dummy_data()
