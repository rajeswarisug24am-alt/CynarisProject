import pandas as pd
from sklearn.datasets import make_classification
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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

# Scale features and apply RFE with Logistic Regression
model = Pipeline([
    ("scaler", StandardScaler()),
    ("rfe", RFE(
        estimator=LogisticRegression(max_iter=1000),
        n_features_to_select=5
    ))
])

model.fit(X_df, y)

# Get RFE results
rfe = model.named_steps["rfe"]

results = pd.DataFrame({
    "Feature": feature_names,
    "Ranking": rfe.ranking_,
    "Selected": rfe.support_
})

# Display selected and eliminated features
print("\nFeature Selection Results:")
print(results.sort_values("Ranking").to_string(index=False))

print("\nTop 5 Selected Features:")
print(results[results["Selected"]]["Feature"].tolist())

print("\nEliminated Features:")
eliminated = results[~results["Selected"]]

for _, row in eliminated.sort_values("Ranking").iterrows():
    print(
        f"{row['Feature']} - Eliminated "
        f"(RFE ranking: {row['Ranking']})"
    )

print("\nRFE feature selection completed!")