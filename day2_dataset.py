import pandas as pd

# Load Indian rainfall CSV dataset
df = pd.read_csv("data/indian_rainfall.csv")

# Print dataset shape
print("===== DATASET SHAPE =====")
print(df.shape)

# Print data types
print("\n===== DATA TYPES =====")
print(df.dtypes)

# Print first 10 rows
print("\n===== FIRST 10 ROWS =====")
print(df.head(10))

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

# 1. FILTER: Select rows where State is Karnataka
filtered_df = df[df["State"].astype(str).str.contains("Karnataka", case=False, na=False)]
print("\n===== FILTER =====")
print(filtered_df.head())

# 2. GROUPBY: Calculate average daily rainfall for each state
grouped_df = df.groupby("State")["Daily Actual"].mean().reset_index()
print("\n===== GROUPBY =====")
print(grouped_df.head())

# 3. MERGE: Combine two DataFrames using State as the common column
state_info = df[["State"]].drop_duplicates()
state_rainfall = df.groupby("State")["Daily Actual"].mean().reset_index()
merged_df = pd.merge(state_info, state_rainfall, on="State")
print("\n===== MERGE =====")
print(merged_df.head())

# 4. PIVOT TABLE: Show average daily rainfall by state
pivot_df = pd.pivot_table(
    df,
    values="Daily Actual",
    index="State",
    aggfunc="mean"
)
print("\n===== PIVOT TABLE =====")
print(pivot_df.head())


# Clean the DataFrame by removing missing values and duplicate rows
cleaned_df = df.dropna().drop_duplicates()

# Export cleaned data as CSV
cleaned_df.to_csv("data/processed/cleaned_rainfall.csv", index=False)

# Export cleaned data as Parquet
cleaned_df.to_parquet("data/processed/cleaned_rainfall.parquet", index=False)

# Compare file sizes in KB
import os

csv_size = os.path.getsize("data/processed/cleaned_rainfall.csv") / 1024
parquet_size = os.path.getsize("data/processed/cleaned_rainfall.parquet") / 1024

print("\n===== FILE SIZE COMPARISON =====")
print(f"CSV Size: {csv_size:.2f} KB")
print(f"Parquet Size: {parquet_size:.2f} KB")