import unittest
import pandas as pd

from sklearn.model_selection import train_test_split

from day3_smote_imbalanced_data import (
    create_dataset,
    balance_dataset
)


class TestSMOTE(unittest.TestCase):

    def test_dataset_creation(self):
        X, y = create_dataset()

        self.assertEqual(X.shape, (1000, 6))
        self.assertEqual(len(y), 1000)

    def test_smote_balances_data(self):
        X, y = create_dataset()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        X_resampled, y_resampled, scaler = balance_dataset(
            X_train, y_train
        )

        counts = pd.Series(y_resampled).value_counts()

        self.assertEqual(counts.nunique(), 1)
        self.assertGreater(len(X_resampled), len(X_train))

    def test_original_data_is_imbalanced(self):
        X, y = create_dataset()

        counts = pd.Series(y).value_counts()

        self.assertNotEqual(counts.nunique(), 1)


if __name__ == "__main__":
    unittest.main()