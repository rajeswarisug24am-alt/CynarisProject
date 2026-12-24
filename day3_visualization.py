
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("indian_rainfall.csv.csv")

# Select numerical columns
numeric_df = df.select_dtypes(include="number")

# 1. Distribution of each numeric column
numeric_df.hist(figsize=(12, 8), bins=20)
plt.suptitle("Distribution of Numerical Columns")
plt.tight_layout()
plt.show()

# 2. Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# 3. Top-10 Category Counts
categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns

if len(categorical_columns) > 0:
    column = categorical_columns[0]

    top10 = df[column].value_counts().head(10)

    plt.figure(figsize=(10, 5))
    sns.barplot(x=top10.index, y=top10.values)

    plt.title(f"Top 10 Categories in {column}")
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
else:
    print("No categorical columns found.")

print("All visualizations completed!")