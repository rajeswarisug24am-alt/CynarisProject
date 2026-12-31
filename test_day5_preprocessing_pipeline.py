# Unit tests for Day 5 preprocessing pipeline

import unittest
import pandas as pd

from day5_preprocessing_pipeline import (
    create_dataset,
    create_preprocessor,
    preprocess_dataset
)


class TestPreprocessingPipeline(unittest.TestCase):

    # Test dataset creation
    def test_dataset_creation(self):
        df = create_dataset()

        self.assertEqual(df.shape, (10, 5))
        self.assertIn("Performance", df.columns)

    # Test missing values exist
    def test_missing_values(self):
        df = create_dataset()

        self.assertGreater(df.isnull().sum().sum(), 0)

    # Test preprocessing pipeline creation
    def test_preprocessor_creation(self):
        preprocessor = create_preprocessor()

        self.assertIsNotNone(preprocessor)

    # Test processed data contains no missing values
    def test_preprocessing_output(self):
        df = create_dataset()

        X_train, X_test, y_train, y_test, preprocessor = (
            preprocess_dataset(df)
        )

        self.assertEqual(X_train.shape[0], 8)
        self.assertEqual(X_test.shape[0], 2)

        self.assertEqual(X_train.shape[1], X_test.shape[1])

        self.assertEqual(len(y_train), 8)
        self.assertEqual(len(y_test), 2)

        self.assertFalse(
            pd.DataFrame(X_train.toarray()
            if hasattr(X_train, "toarray")
            else X_train).isnull().any().any()
        )


if __name__ == "__main__":
    unittest.main()