from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Load the Data Set
housing = pd.read_csv("housing.csv")
print(housing)

# 2. Create a StratifiedShuffleSplit test set
housing['income_cat'] = pd.cut(housing['median_income'],
                               bins=[0.0, 1.5, 3.0, 4.5, 6.0,np.inf],
                               labels=[1, 2, 3, 4, 5])

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index, test_index in split.split(housing, housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop('income_cat', axis=1)
    strat_test_set = housing.loc[test_index].drop('income_cat', axis=1)

# We will work on copy of training data
housing = strat_train_set.copy()
print(housing)

# 3. Separate features and labels
housing_labels = housing['median_house_value'].copy()
housing = housing.drop('median_house_value', axis=1)

print(housing)
print("=======================================================================================================")
print(housing_labels)

# 4. Separate numerical and categorical columns
num_attribs = housing.drop('ocean_proximity', axis=1).columns.tolist()
cat_attribs = ['ocean_proximity'] 
    
# 5. Lets make the pipelines
# For numerical Columns
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# For categorical Columns
cat_pipeline = Pipeline([
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Construct the full pipeline
fullpipeline = ColumnTransformer([
    ("num", num_pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs)
])

# 6. Transform the data
housing_prepared = fullpipeline.fit_transform(housing)
print(housing_prepared.shape)

# Convert transformed data into DataFrame with column names
housing = pd.DataFrame(
    housing_prepared,
    columns = num_attribs + list(fullpipeline.named_transformers_['cat']['onehot'].get_feature_names_out(cat_attribs)),
    index = housing.index
)

print(housing)

# 7. Train the model

# Linear Regression Model
lin_reg = LinearRegression()
lin_reg.fit(housing, housing_labels)
lin_preds = lin_reg.predict(housing)
# lin_rmse = root_mean_squared_error(housing_labels, lin_preds)
# print(f"The root mean squared error for Linear Regressor is {lin_rmse}")
lin_rmses = -cross_val_score(lin_reg, housing, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print(pd.Series(lin_rmses).describe())
print("===============================================================================================================")
# Decision Tree Regressor Model
dec_reg = DecisionTreeRegressor()
dec_reg.fit(housing, housing_labels)
dec_preds = dec_reg.predict(housing)
# dec_rmse = root_mean_squared_error(housing_labels, dec_preds)
dec_rmses = -cross_val_score(dec_reg, housing, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print(pd.Series(dec_rmses).describe())
# print(f"The root mean squared error for Decision Tree Regressor is {dec_rmses}")
print("===============================================================================================================")
# Randomforest Regressor Model
random_reg = RandomForestRegressor()
random_reg.fit(housing, housing_labels)
random_preds = random_reg.predict(housing)
# random_rmse = root_mean_squared_error(housing_labels, random_preds)
# print(f"The root mean squared error for Randomforest Regressor is {random_rmse}")
random_rmses = -cross_val_score(random_reg, housing, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print(pd.Series(random_rmses).describe())


# Put all RMSE results in DataFrame
results = pd.DataFrame({
    "Linear Regression": lin_rmses,
    "Decision Tree": dec_rmses,
    "Random Forest": random_rmses
})

# Convert to long format for seaborn
results_melted = results.melt(var_name="Model", value_name="RMSE")

# Boxplot (seaborn)
plt.figure(figsize=(8,6))
sns.boxplot(x="Model", y="RMSE", data=results_melted, color="lightblue")
sns.stripplot(x="Model", y="RMSE", color="black", alpha=0.6, data=results_melted)
plt.title("Cross Validation RMSE Comparison", fontsize=14)
plt.show()

# Mean RMSE bar chart (matplotlib)
mean_rmse = results.mean()
plt.figure(figsize=(6,4))
mean_rmse.plot(kind="bar", color=["skyblue", "orange", "green"])
plt.ylabel("Mean RMSE")
plt.title("Average RMSE for Models")
plt.show()