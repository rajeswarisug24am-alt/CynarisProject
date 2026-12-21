
# W2D3 - Feature Selection using SelectKBest
# Identify the top 5 important features

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif

# 1. Create sample dataset
X, y = make_classification(
    n_samples=200,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    random_state=42
)

# Give meaningful names to features
feature_names = [
    "Study_Hours",
    "Attendance",
    "Assignment_Score",
    "Sleep_Hours",
    "Previous_Marks",
    "Screen_Time",
    "Exercise_Hours",
    "Class_Participation",
    "Revision_Time",
    "Break_Time"
]

X = pd.DataFrame(X, columns=feature_names)
y = pd.Series(y, name="Result")

print("===== ORIGINAL FEATURES =====")
print(X.head())

# 2. Apply SelectKBest
selector = SelectKBest(score_func=f_classif, k=5)
selector.fit(X, y)

# 3. Get feature scores
feature_scores = pd.DataFrame({
    "Feature": feature_names,
    "Score": selector.scores_,
    "Selected": selector.get_support()
})

feature_scores = feature_scores.sort_values(
    by="Score", ascending=False
)

print("\n===== FEATURE SCORES =====")
print(feature_scores.to_string(index=False))

# 4. Display top 5 features
top_5_features = feature_scores.head(5)

print("\n===== TOP 5 SELECTED FEATURES =====")
print(top_5_features.to_string(index=False))

# 5. Create dataset with selected features
X_selected = selector.transform(X)

selected_df = pd.DataFrame(
    X_selected,
    columns=selector.get_feature_names_out()
)

print("\n===== DATASET AFTER FEATURE SELECTION =====")
print(selected_df.head())

print("\nOriginal number of features:", X.shape[1])
print("Selected number of features:", selected_df.shape[1])

print("\n===== FEATURE SELECTION COMPLETED SUCCESSFULLY =====")

