import numpy as np
import pandas as pd

# Read CSV dataset
df = pd.read_csv("data/students.csv")

print("===== ORIGINAL DATASET =====")
print(df)

# Convert CSV data into NumPy array
data = df.to_numpy()

# Calculate Mean
mean_values = np.mean(data, axis=0)

# Calculate Standard Deviation
std_values = np.std(data, axis=0)

# Calculate Correlation
correlation = np.corrcoef(data, rowvar=False)

print("\n===== MEAN =====")
print("Hours Studied, Marks, Attendance:")
print(mean_values)

print("\n===== STANDARD DEVIATION =====")
print(std_values)

print("\n===== CORRELATION MATRIX =====")
print(correlation)

print("\n===== TASK COMPLETED =====")