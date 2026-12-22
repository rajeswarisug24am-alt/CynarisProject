
# W2D2 - Feature Scaling
# StandardScaler, MinMaxScaler, RobustScaler and Normalizer

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    Normalizer
)

# 1. Create sample numerical dataset
df = pd.DataFrame({
    "Study_Hours": [1, 2, 3, 4, 5, 6, 8, 10, 15, 30],
    "Marks": [20, 25, 30, 35, 40, 50, 60, 70, 85, 100],
    "Attendance": [40, 50, 55, 60, 65, 70, 75, 80, 90, 100]
})

print("===== ORIGINAL DATA =====")
print(df)

# 2. Apply StandardScaler
standard_scaler = StandardScaler()
standard_data = standard_scaler.fit_transform(df)

standard_df = pd.DataFrame(
    standard_data, columns=df.columns
)

print("\n===== STANDARD SCALER =====")
print(standard_df.round(2))

# 3. Apply MinMaxScaler
minmax_scaler = MinMaxScaler()
minmax_data = minmax_scaler.fit_transform(df)

minmax_df = pd.DataFrame(
    minmax_data, columns=df.columns
)

print("\n===== MINMAX SCALER =====")
print(minmax_df.round(2))

# 4. Apply RobustScaler
robust_scaler = RobustScaler()
robust_data = robust_scaler.fit_transform(df)

robust_df = pd.DataFrame(
    robust_data, columns=df.columns
)

print("\n===== ROBUST SCALER =====")
print(robust_df.round(2))

# 5. Apply Normalizer
normalizer = Normalizer()
normalized_data = normalizer.fit_transform(df)

normalized_df = pd.DataFrame(
    normalized_data, columns=df.columns
)

print("\n===== NORMALIZER =====")
print(normalized_df.round(2))

# 6. Plot distributions before and after scaling
datasets = {
    "Original": df,
    "StandardScaler": standard_df,
    "MinMaxScaler": minmax_df,
    "RobustScaler": robust_df,
    "Normalizer": normalized_df
}

fig, axes = plt.subplots(5, 3, figsize=(15, 18))

for row, (name, data) in enumerate(datasets.items()):
    for col, feature in enumerate(df.columns):
        sns.histplot(
            data[feature],
            kde=True,
            ax=axes[row, col]
        )
        axes[row, col].set_title(f"{name} - {feature}")

plt.tight_layout()
plt.savefig("all_scalers_distributions.png")
plt.show()

# 7. Compare scaling techniques
comparison = pd.DataFrame({
    "Scaler": [
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "Normalizer"
    ],
    "Purpose": [
        "Mean 0 and standard deviation 1",
        "Scales values between 0 and 1",
        "Uses median and IQR",
        "Scales each row to unit norm"
    ],
    "Outlier Handling": [
        "Sensitive",
        "Sensitive",
        "More robust",
        "Does not specifically handle outliers"
    ]
})

print("\n===== SCALER COMPARISON =====")
print(comparison.to_string(index=False))

print("\n===== FEATURE SCALING COMPLETED SUCCESSFULLY =====")