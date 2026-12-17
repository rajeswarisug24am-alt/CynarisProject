import pandas as pd
import numpy as np

# Load the rainfall dataset
df = pd.read_csv("indian_rainfall.csv.csv")

# Display statistical summary
print("\n1. DATA DESCRIPTION")
print(df.describe())

# Display dataset information
print("\n2. DATA INFORMATION")
df.info()

# Check missing values
print("\n3. MISSING VALUES")
print(df.isnull().sum())

# Document observations
print("\n4. FIVE OBSERVATIONS")
print("1. Dataset contains rainfall-related records.")
print("2. Describe provides statistical information.")
print("3. Info displays column names and data types.")
print("4. Isnull identifies missing values.")
print("5. Missing values should be handled before ML.")