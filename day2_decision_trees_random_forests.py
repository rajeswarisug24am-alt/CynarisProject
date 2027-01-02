# W3D2: Decision Trees and Random Forests
# Train, evaluate and compare two classification models.

import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def load_dataset():
    """Load the Wine dataset."""
    wine = load_wine()

    X = pd.DataFrame(
        wine.data,
        columns=wine.feature_names
    )
    y = wine.target

    return X, y


def train_models(X_train, y_train):
    """Train Decision Tree and Random Forest models."""

    models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return models


def evaluate_models(models, X_test, y_test):
    """Evaluate models and return comparison results."""

    results = []

    for name, model in models.items():
        predictions = model.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, average="weighted"
            ),
            "Recall": recall_score(
                y_test, predictions, average="weighted"
            ),
            "F1 Score": f1_score(
                y_test, predictions, average="weighted"
            )
        })

    return pd.DataFrame(results)


def main():
    # Load dataset
    X, y = load_dataset()

    print("Dataset shape:", X.shape)
    print("\nFirst five records:")
    print(X.head())

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train both models
    models = train_models(X_train, y_train)

    # Evaluate and compare models
    results = evaluate_models(models, X_test, y_test)

    print("\nModel Comparison:")
    print(results.to_string(index=False))

    # Save comparison results
    results.to_csv(
        "decision_tree_random_forest_results.csv",
        index=False
    )

    # Display feature importance
    for name, model in models.items():
        importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": model.feature_importances_
        })

        importance = importance.sort_values(
            by="Importance",
            ascending=False
        )

        print(f"\n{name} Feature Importance:")
        print(importance.to_string(index=False))


if __name__ == "__main__":
    main()