
# W2D1 - Categorical Encoding
# Applying LabelEncoder, OneHotEncoder and OrdinalEncoder

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

# -----------------------------------
# 1. Create Sample Dataset
# -----------------------------------

df = pd.DataFrame({
    "Department": ["IT", "HR", "Finance", "IT", "HR"],
    "Experience": ["Beginner", "Intermediate", "Advanced",
                   "Beginner", "Advanced"],
    "Performance": ["Good", "Average", "Excellent",
                    "Good", "Average"]
})

print("===== ORIGINAL DATASET =====")
print(df)

# -----------------------------------
# 2. Label Encoding
# -----------------------------------

print("\n===== LABEL ENCODING =====")

label_encoder = LabelEncoder()

df["Department_Label"] = label_encoder.fit_transform(
    df["Department"]
)

print(df[["Department", "Department_Label"]])

print("\nLabel Mapping:")
for category, encoded_value in zip(
    label_encoder.classes_,
    label_encoder.transform(label_encoder.classes_)
):
    print(f"{category} = {encoded_value}")

# -----------------------------------
# 3. One-Hot Encoding
# -----------------------------------

print("\n===== ONE-HOT ENCODING =====")

onehot_encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

onehot_values = onehot_encoder.fit_transform(
    df[["Department"]]
)

onehot_df = pd.DataFrame(
    onehot_values.astype(int),
    columns=onehot_encoder.get_feature_names_out(["Department"])
)

print(onehot_df)

# -----------------------------------
# 4. Ordinal Encoding
# -----------------------------------

print("\n===== ORDINAL ENCODING =====")

ordinal_encoder = OrdinalEncoder(
    categories=[["Beginner", "Intermediate", "Advanced"]]
)

df["Experience_Encoded"] = ordinal_encoder.fit_transform(
    df[["Experience"]]
).astype(int)

print(df[["Experience", "Experience_Encoded"]])

# -----------------------------------
# 5. Compare Encoding Techniques
# -----------------------------------

print("\n===== ENCODING COMPARISON =====")

comparison = pd.DataFrame({
    "Encoding Technique": [
        "LabelEncoder",
        "OneHotEncoder",
        "OrdinalEncoder"
    ],
    "Output": [
        "Integer labels",
        "Separate binary columns",
        "Ordered integer values"
    ],
    "Main Advantage": [
        "Simple and easy",
        "Avoids artificial category order",
        "Preserves meaningful order"
    ],
    "Trade-off": [
        "May imply false ordering",
        "Can increase number of columns",
        "May imply numerical distances"
    ]
})

print(comparison.to_string(index=False))

print("\n===== TASK COMPLETED SUCCESSFULLY =====")