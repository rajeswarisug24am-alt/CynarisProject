# Week 2 - Day 5
# Project: End-to-End Preprocessing Pipeline

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# STEP 1: Create sample dataset

data = {
    "Age": [22, 25, 30, np.nan, 28, 35, 40, 32, 26, 29],
    "Salary": [25000, 30000, 45000, 50000, np.nan,
               60000, 75000, 55000, 35000, 40000],
    "Department": [
        "IT", "HR", "Finance", "IT", "HR",
        "Finance", "IT", "HR", "Finance", "IT"
    ],
    "Experience": [
        "Beginner", "Intermediate", "Advanced",
        "Beginner", "Intermediate", "Advanced",
        "Advanced", "Intermediate", "Beginner", "Advanced"
    ],
    "Performance": [
        0, 1, 1, 0, 1, 1, 1, 0, 0, 1
    ]
}

df = pd.DataFrame(data)

print("\nOriginal Dataset:")
print(df)

print("\nMissing Values:")
print(df.isnull().sum())


# STEP 2: Separate features and target

X = df.drop("Performance", axis=1)
y = df["Performance"]


# STEP 3: Identify numerical and categorical columns

numerical_features = ["Age", "Salary"]

categorical_features = ["Department", "Experience"]


# STEP 4: Create numerical preprocessing pipeline

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])


# STEP 5: Create categorical preprocessing pipeline

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# STEP 6: Combine both pipelines

preprocessor = ColumnTransformer(transformers=[
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# STEP 7: Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# STEP 8: Fit and transform training data

X_train_processed = preprocessor.fit_transform(X_train)


# STEP 9: Transform testing data

X_test_processed = preprocessor.transform(X_test)


# STEP 10: Display results

print("\n========== PREPROCESSING RESULTS ==========")

print("\nTraining Data Shape Before Processing:")
print(X_train.shape)

print("\nTraining Data Shape After Processing:")
print(X_train_processed.shape)

print("\nTesting Data Shape After Processing:")
print(X_test_processed.shape)

print("\nProcessed Training Data:")
print(X_train_processed.toarray())

print("\nPreprocessing Pipeline Completed Successfully!")