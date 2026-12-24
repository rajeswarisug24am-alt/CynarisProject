# Week 2 – Feature Engineering Notes

## Day 1: Categorical Encoding

Applied three encoding techniques:

- **LabelEncoder:** Converts categories into integer labels.
- **OneHotEncoder:** Creates separate binary columns for categories.
- **OrdinalEncoder:** Converts ordered categories into numerical values.

### Trade-offs
- LabelEncoder may introduce artificial ordering.
- OneHotEncoder can increase the number of columns.
- OrdinalEncoder requires a meaningful category order.

## Day 2: Feature Scaling

Applied three scaling techniques:

- **StandardScaler:** Standardizes features using mean and standard deviation.
- **MinMaxScaler:** Scales values into a specified range.
- **RobustScaler:** Uses median and interquartile range and is less sensitive to outliers.

Generated distribution plots to compare the scaling results.

## Day 3: Feature Selection

Used SelectKBest with the ANOVA F-test (`f_classif`) to select the top five features.

### Why Feature Selection Matters

- Reduces the number of input features.
- Helps remove less informative features.
- Can reduce model complexity.
- May improve model performance.

Note: The demonstration uses synthetic data. Feature scores should not be interpreted as real-world evidence.