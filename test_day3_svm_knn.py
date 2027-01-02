# W3D3: Unit tests for SVM and KNN

import unittest

from sklearn.model_selection import train_test_split

from day3_svm_knn import (
    load_dataset,
    train_models,
    evaluate_models
)


class TestSVMKNN(unittest.TestCase):

    def setUp(self):
        """Load data and prepare trained models."""

        self.X, self.y = load_dataset()

        X_train, self.X_test, y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=0.2,
            random_state=42,
            stratify=self.y
        )

        self.models = train_models(X_train, y_train)

    def test_dataset_loading(self):
        """Check that dataset loads correctly."""

        self.assertGreater(len(self.X), 0)
        self.assertEqual(len(self.X), len(self.y))

    def test_models_created(self):
        """Check that both models are available."""

        self.assertIn("SVM", self.models)
        self.assertIn("KNN", self.models)

    def test_predictions(self):
        """Check that models generate predictions."""

        for model in self.models.values():
            predictions = model.predict(self.X_test)

            self.assertEqual(
                len(predictions),
                len(self.y_test)
            )

    def test_evaluation_metrics(self):
        """Check that evaluation metrics are valid."""

        results = evaluate_models(
            self.models,
            self.X_test,
            self.y_test
        )

        self.assertEqual(len(results), 2)

        metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        for metric in metrics:
            self.assertIn(metric, results.columns)
            self.assertTrue(results[metric].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()