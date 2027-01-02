# W3D3: SVM and KNN
# Train, evaluate and compare SVM and KNN classifiers.

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# 1. Load dataset
def load_dataset():
    """Load the Breast Cancer dataset."""

    dataset = load_breast_cancer()

    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    y = dataset.target

    return X, y


# 2. Create and train models
def train_models(X_train, y_train):
    """Create and train SVM and KNN models."""

    models = {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale"
            ))
        ]),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=5
            ))
        ])
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"{name} trained successfully!")

    return models


# 3. Evaluate models
def evaluate_models(models, X_test, y_test):
    """Calculate classification performance metrics."""

    results = []

    for name, model in models.items():

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            average="weighted"
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted"
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted"
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        print(f"\n========== {name} ==========")

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        print("\nClassification Report:")
        print(classification_report(y_test, predictions))

    return pd.DataFrame(results)


# 4. Main program
def main():

    # Load dataset
    X, y = load_dataset()

    print("Dataset loaded successfully!")
    print("\nDataset shape:", X.shape)
    print("\nFirst five records:")
    print(X.head())

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Train models
    models = train_models(X_train, y_train)

    # Evaluate models
    results = evaluate_models(
        models,
        X_test,
        y_test
    )

    # Display comparison
    print("\n========== MODEL COMPARISON ==========")

    print(
        results.round(4).to_string(index=False)
    )

    # Save results
    results.to_csv(
        "svm_knn_comparison_results.csv",
        index=False
    )

    print("\nResults saved successfully!")


if __name__ == "__main__":
    main()