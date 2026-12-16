
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

# Create sample dataset
data = {
    "Age": [22, 25, np.nan, 28, 24],
    "Salary": [20000, 30000, 25000, np.nan, 28000]
}

df = pd.DataFrame(data)

# Fill missing values using the mean
imputer = SimpleImputer(strategy="mean")
df[["Age", "Salary"]] = imputer.fit_transform(df[["Age", "Salary"]])

# Test 1: Check for missing values
assert df.isnull().sum().sum() == 0

# Test 2: Check the number of rows
assert len(df) == 5

# Test 3: Check column names
assert list(df.columns) == ["Age", "Salary"]

# Test 4: Check data types
assert df["Age"].dtype in [np.dtype("float64"), np.dtype("int64")]

print("All tests passed successfully!")