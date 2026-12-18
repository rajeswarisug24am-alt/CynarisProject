import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

# Step 1: Create a sample dataset
data = {
    "Name": ["Arun", "Priya", "Kumar", "Divya", "Ravi"],
    "Age": [22, 25, np.nan, 28, 24],
    "Salary": [20000, 30000, 25000, np.nan, 28000],
    "Department": ["IT", "HR", "IT", "HR", "IT"]
}

df = pd.DataFrame(data)

# Step 2: Inspect the dataset
print("Original Dataset:")
print(df)

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Step 3: Clean missing numerical values
imputer = SimpleImputer(strategy="mean")

df[["Age", "Salary"]] = imputer.fit_transform(
    df[["Age", "Salary"]]
)

# Step 4: Remove duplicate rows
df = df.drop_duplicates()

# Step 5: Inspect cleaned dataset
print("\nCleaned Dataset:")
print(df)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# Step 6: Save cleaned dataset
df.to_csv("data/processed/day3_cleaned_data.csv", index=False)

print("\nCleaned dataset saved successfully!")