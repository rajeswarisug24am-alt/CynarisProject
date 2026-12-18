import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Create a sample dataset
data = {
    "Hours_Studied": [2, 3, 4, 5, 6, 7, 8, 9],
    "Marks": [40, 45, 55, 60, 70, 75, 85, 95],
    "Attendance": [65, 70, 75, 80, 85, 90, 95, 98]
}

df = pd.DataFrame(data)

# 2. Inspect the dataset
print("Dataset:")
print(df)

print("\nDataset Information:")
print(df.describe())

# 3. Histogram - Distribution of marks
plt.figure(figsize=(8, 5))
sns.histplot(df["Marks"], bins=5, kde=True)
plt.title("Distribution of Student Marks")
plt.xlabel("Marks")
plt.ylabel("Frequency")
plt.savefig("marks_distribution.png")
plt.show()

# 4. Scatter Plot - Study hours vs marks
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Hours_Studied",
    y="Marks"
)
plt.title("Study Hours vs Marks")
plt.savefig("study_hours_vs_marks.png")
plt.show()

# 5. Correlation Heatmap
plt.figure(figsize=(8, 5))
correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

# 6. Line Plot - Attendance trend
plt.figure(figsize=(8, 5))
sns.lineplot(
    data=df,
    x="Hours_Studied",
    y="Attendance",
    marker="o"
)

plt.title("Study Hours vs Attendance")
plt.savefig("attendance_trend.png")
plt.show()

print("\nAll visualisations created successfully!")