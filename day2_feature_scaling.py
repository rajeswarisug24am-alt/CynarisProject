
# W2D2 - Feature Scaling
# Applying StandardScaler, MinMaxScaler and RobustScaler

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

# 1. Create sample dataset
df = pd.DataFrame({
    "Study_Hours": [2, 3, 4, 5, 6, 7, 8, 10, 12, 20],
    "Marks": [35, 40, 45, 50, 55, 60, 65, 70, 80, 100]
})

print("===== ORIGINAL DATA =====")
print(df)

# 2. Apply StandardScaler
standard_scaler = StandardScaler()
standard_scaled = standard_scaler.fit_transform(df)

standard_df = pd.DataFrame(
    standard_scaled,
    columns=["Study_Hours", "Marks"]
)

print("\n===== STANDARD SCALER =====")
print(standard_df.round(2))

# 3. Apply MinMaxScaler
minmax_scaler = MinMaxScaler()
minmax_scaled = minmax_scaler.fit_transform(df)

minmax_df = pd.DataFrame(
    minmax_scaled,
    columns=["Study_Hours", "Marks"]
)

print("\n===== MINMAX SCALER =====")
print(minmax_df.round(2))

# 4. Apply RobustScaler
robust_scaler = RobustScaler()
robust_scaled = robust_scaler.fit_transform(df)

robust_df = pd.DataFrame(
    robust_scaled,
    columns=["Study_Hours", "Marks"]
)

print("\n===== ROBUST SCALER =====")
print(robust_df.round(2))

# 5. Plot distributions before and after scaling
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

sns.histplot(df["Study_Hours"], kde=True, ax=axes[0, 0])
axes[0, 0].set_title("Before Scaling - Study Hours")

sns.histplot(standard_df["Study_Hours"], kde=True, ax=axes[0, 1])
axes[0, 1].set_title("After StandardScaler")

sns.histplot(minmax_df["Study_Hours"], kde=True, ax=axes[1, 0])
axes[1, 0].set_title("After MinMaxScaler")

sns.histplot(robust_df["Study_Hours"], kde=True, ax=axes[1, 1])
axes[1, 1].set_title("After RobustScaler")

plt.tight_layout()
plt.savefig("feature_scaling_distributions.png")
plt.show()

print("\n===== FEATURE SCALING COMPLETED SUCCESSFULLY =====")
