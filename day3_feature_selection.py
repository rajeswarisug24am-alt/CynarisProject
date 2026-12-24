import pandas as pd
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif, chi2
from sklearn.preprocessing import MinMaxScaler

# Create a sample classification dataset
X, y = make_classification(
    n_samples=200,
    n_features=10,
    n_informative=5,
    n_redundant=0,
    random_state=42
)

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

X_df = pd.DataFrame(X, columns=feature_names)

# chi2 requires non-negative values
X_nonnegative = MinMaxScaler().fit_transform(X_df)

# Select top 5 using f_classif
selector_f = SelectKBest(score_func=f_classif, k=5)
selector_f.fit(X_df, y)

# Select top 5 using chi2
selector_chi = SelectKBest(score_func=chi2, k=5)
selector_chi.fit(X_nonnegative, y)

# Compare feature scores and rankings
results = pd.DataFrame({
    "Feature": feature_names,
    "f_classif_score": selector_f.scores_,
    "chi2_score": selector_chi.scores_
})

results["f_classif_rank"] = (
    results["f_classif_score"].rank(ascending=False).astype(int)
)

results["chi2_rank"] = (
    results["chi2_score"].rank(ascending=False).astype(int)
)

results = results.sort_values("f_classif_rank")

print("\nFeature Ranking Comparison:")
print(results.to_string(index=False))

print("\nTop 5 features using f_classif:")
print(results.nsmallest(5, "f_classif_rank")["Feature"].tolist())

print("\nTop 5 features using chi2:")
print(results.nsmallest(5, "chi2_rank")["Feature"].tolist())

print("\nFeature selection comparison completed!")