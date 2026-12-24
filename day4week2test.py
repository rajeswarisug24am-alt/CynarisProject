# W2D4: TRAIN/TEST SPLIT & CROSS-VALIDATION
# Using NumPy, Pandas and Scikit-Learn

# 1. Import Libraries
import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("=" * 50)
print("TRAIN/TEST SPLIT & CROSS-VALIDATION")
print("=" * 50)

# 2. Load Dataset
iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["target"] = iris.target

print("\n1. DATASET INFORMATION")
print(df.head())
print("Dataset Shape:", df.shape)

# 3. Separate Features and Target
X = df.drop("target", axis=1)
y = df["target"]

print("\n2. FEATURES AND TARGET")
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n3. TRAIN/TEST SPLIT")
print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# 5. Create Pipeline and Train Model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=200)
)

model.fit(X_train, y_train)

print("\n4. MODEL TRAINING")
print("Model trained successfully!")

# 6. Model Testing
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n5. MODEL EVALUATION")
print("Test Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 7. K-Fold Cross Validation
kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=kfold,
    scoring="accuracy"
)

print("\n6. CROSS-VALIDATION RESULTS")

for i, score in enumerate(cv_scores, 1):
    print(f"Fold {i} Accuracy: {score * 100:.2f}%")

print("Average Accuracy:", round(np.mean(cv_scores) * 100, 2), "%")

# 8. RUNNING TESTS
print("\n8. RUNNING TESTS")
print("=" * 50)

assert X.shape == (150, 4)
print("Test 1 Passed: Dataset shape is correct")

assert len(X_train) == 120
print("Test 2 Passed: Training data is correct")

assert len(X_test) == 30
print("Test 3 Passed: Testing data is correct")

assert len(y_pred) == len(y_test)
print("Test 4 Passed: Predictions generated")

assert 0 <= accuracy <= 1
print("Test 5 Passed: Accuracy is valid")

assert len(cv_scores) == 5
print("Test 6 Passed: Five-fold validation completed")

assert np.all((cv_scores >= 0) & (cv_scores <= 1))
print("Test 7 Passed: Cross-validation scores are valid")

print("\nALL TESTS PASSED SUCCESSFULLY!")

print("=" * 50)
print("W2D4 TASK COMPLETED!")
print("=" * 50)