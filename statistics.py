import numpy as np
import pandas as pd

# Load CSV dataset
df = pd.read_csv("data/students.csv")

print("Dataset:")
print(df)

# Convert to NumPy array
data = df.to_numpy()

# Calculate mean
print("\nMean:")
print(np.mean(data, axis=0))

# Calculate standard deviation
print("\nStandard Deviation:")
print(np.std(data, axis=0))

# Calculate correlation
print("\nCorrelation Matrix:")
print(np.corrcoef(data, rowvar=False))