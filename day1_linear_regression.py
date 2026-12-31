import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# 1. Load dataset
diabetes = load_diabetes()

X = pd.DataFrame(
    diabetes.data,
    columns=diabetes.feature_names
)
y = diabetes.target

print("Dataset loaded successfully!")
print("\nDataset Shape:", X.shape)
print("\nFirst 5 Records:")
print(X.head())

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 3. Define three models
models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),

    "Lasso Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(alpha=0.1, max_iter=10000))
    ])
}

results = []
predictions = {}

# 4. Train and evaluate all models
for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    predictions[name] = y_pred

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "R2 Score": round(r2, 4)
    })

    print(f"\n{name} trained successfully!")

# 5. Display comparison results table
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Export results table
results_df.to_csv("model_comparison_results.csv", index=False)

# 6. Print Linear Regression coefficients
linear_model = models["Linear Regression"]

print("\nLinear Regression Intercept:")
print(linear_model.intercept_)

print("\nLinear Regression Coefficients:")
for feature, coefficient in zip(X.columns, linear_model.coef_):
    print(f"{feature}: {coefficient:.4f}")

# 7. Plot Predicted vs Actual for all models
plt.figure(figsize=(8, 6))

for name, y_pred in predictions.items():
    plt.scatter(y_test, y_pred, label=name, alpha=0.6)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Predicted vs Actual - Model Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("predicted_vs_actual.png")
plt.show()

# 8. Plot Residuals for all models
plt.figure(figsize=(8, 6))

for name, y_pred in predictions.items():
    residuals = y_test - y_pred
    plt.scatter(y_pred, residuals, label=name, alpha=0.6)

plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot - Model Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("residuals_plot.png")
plt.show()

print("\nAll three models evaluated successfully!")
print("Results saved to model_comparison_results.csv")