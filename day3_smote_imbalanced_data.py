import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from imblearn.over_sampling import SMOTE


def create_dataset():
    """Create an imbalanced classification dataset."""

    X, y = make_classification(
        n_samples=1000,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        weights=[0.90, 0.10],
        random_state=42
    )

    return X, y


def balance_dataset(X_train, y_train):
    """Scale training features and apply SMOTE."""

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    smote = SMOTE(random_state=42)

    X_resampled, y_resampled = smote.fit_resample(
        X_scaled, y_train
    )

    return X_resampled, y_resampled, scaler


def main():
    print("=" * 50)
    print("SMOTE - HANDLING IMBALANCED DATA")
    print("=" * 50)

    X, y = create_dataset()

    print("\nOriginal distribution:")
    print(pd.Series(y).value_counts())

    # Split before applying SMOTE
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nBefore SMOTE:")
    print(pd.Series(y_train).value_counts())

    # Apply SMOTE to training data only
    X_resampled, y_resampled, scaler = balance_dataset(
        X_train, y_train
    )

    print("\nAfter SMOTE:")
    print(pd.Series(y_resampled).value_counts())

    # Transform test data using training scaler
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_resampled, y_resampled)

    predictions = model.predict(X_test_scaled)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nSMOTE completed successfully!")


if __name__ == "__main__":
    main()
    