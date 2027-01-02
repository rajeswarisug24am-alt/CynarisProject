# Tests for Decision Trees and Random Forests

import unittest

from sklearn.model_selection import train_test_split

from day2_decision_trees_random_forests import (
    load_dataset,
    train_models,
    evaluate_models
)


class TestDecisionTreesRandomForests(unittest.TestCase):

    def setUp(self):
        """Prepare dataset and train models for testing."""

        self.X, self.y = load_dataset()

        X_train, self.X_test, y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=0.2,
            random_state=42,
            stratify=self.y
        )

        self.models = train_models(X_train, y_train)

    def test_dataset_loaded(self):
        """Check that dataset contains valid data."""

        self.assertGreater(len(self.X), 0)
        self.assertEqual(len(self.X), len(self.y))

    def test_both_models_created(self):
        """Check that both models are trained."""

        self.assertIn("Decision Tree", self.models)
        self.assertIn("Random Forest", self.models)

    def test_models_can_predict(self):
        """Check that both models generate predictions."""

        for model in self.models.values():
            predictions = model.predict(self.X_test)

            self.assertEqual(
                len(predictions),
                len(self.y_test)
            )

    def test_evaluation_results(self):
        """Check that evaluation metrics are generated."""

        results = evaluate_models(
            self.models,
            self.X_test,
            self.y_test
        )

        self.assertEqual(len(results), 2)

        expected_columns = [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        for column in expected_columns:
            self.assertIn(column, results.columns)

        # Classification metrics should be between 0 and 1.
        for metric in ["Accuracy", "Precision", "Recall", "F1 Score"]:
            self.assertTrue(results[metric].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()