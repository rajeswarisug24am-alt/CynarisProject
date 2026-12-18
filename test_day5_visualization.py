
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Run tests without opening graph windows

import matplotlib.pyplot as plt
import seaborn as sns

# Create sample dataset
df = pd.DataFrame({
    "Hours_Studied": [2, 3, 4, 5, 6, 7, 8],
    "Marks": [40, 50, 55, 65, 75, 85, 90],
    "Attendance": [70, 75, 80, 85, 90, 95, 98]
})

# Test 1: Check dataset shape
assert df.shape == (7, 3)

# Test 2: Check missing values
assert df.isnull().sum().sum() == 0

# Test 3: Check mean calculation
assert np.isclose(df["Marks"].mean(), 65.7142857143)

# Test 4: Check correlation
correlation = df.corr(numeric_only=True)
assert correlation.shape == (3, 3)

# Test 5: Check histogram creation
plt.figure()
sns.histplot(data=df, x="Marks")
plt.close()

# Test 6: Check scatter plot creation
plt.figure()
sns.scatterplot(data=df, x="Hours_Studied", y="Marks")
plt.close()

# Test 7: Check heatmap creation
plt.figure()
sns.heatmap(correlation)
plt.close()

# Test 8: Check line plot creation
plt.figure()
sns.lineplot(data=df, x="Hours_Studied", y="Attendance")
plt.close()

print("All 8 tests passed successfully!")