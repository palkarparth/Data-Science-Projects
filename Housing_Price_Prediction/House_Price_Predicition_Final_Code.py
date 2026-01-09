import os
import joblib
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

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attribs, cat_attribs):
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

    return fullpipeline

if not os.path.exists(MODEL_FILE):
    # Lets Train the model
    # Load the Data Set
    housing = pd.read_csv("housing.csv")
    print(housing)

    # Create a StratifiedShuffleSplit test set
    housing['income_cat'] = pd.cut(housing['median_income'],
                                bins=[0.0, 1.5, 3.0, 4.5, 6.0,np.inf],
                                labels=[1, 2, 3, 4, 5])

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index, test_index in split.split(housing, housing['income_cat']):
        housing.loc[test_index].drop('income_cat', axis=1).to_csv("input.csv", index=False)
        strat_train_set = housing.loc[train_index].drop('income_cat', axis=1)
        

    # We will work on copy of training data
    housing = strat_train_set.copy()

    # Separate features and labels
    housing_labels = housing['median_house_value'].copy()
    housing_features = housing.drop('median_house_value', axis=1)

    # Separate numerical and categorical columns
    num_attribs = housing_features.drop('ocean_proximity', axis=1).columns.tolist()
    cat_attribs = ['ocean_proximity']

    pipeline = build_pipeline(num_attribs, cat_attribs)
    print(housing_features)
    housing_prepared = pipeline.fit_transform(housing_features)
    print(housing_prepared)

    # Get one-hot encoder feature names
    cat_encoder = pipeline.named_transformers_['cat']['onehot']
    cat_onehot_attribs = cat_encoder.get_feature_names_out(cat_attribs)

    # Combine numerical + categorical feature names
    full_attribs = num_attribs + cat_onehot_attribs.tolist()

    # Convert to DataFrame
    housing_prepared_df = pd.DataFrame(housing_prepared, columns=full_attribs, index=housing_features.index)
    print(housing_prepared_df)

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared_df, housing_labels)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model is trained. Congrats!")
else:
    # Lets do inference
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv('input.csv')
    transformed_input = pipeline.transform(input_data)
    # Get feature names directly from pipeline
    full_attribs = (
        pipeline.named_transformers_['num'].get_feature_names_out()  # numerical names
        .tolist()
        + pipeline.named_transformers_['cat']['onehot'].get_feature_names_out(['ocean_proximity']).tolist()
    )

    # Convert transformed input back to DataFrame with feature names
    transformed_input_df = pd.DataFrame(transformed_input,
                                        columns=full_attribs,
                                        index=input_data.index)

    # Predict using DataFrame
    predictions = model.predict(transformed_input_df)

    input_data['median_house_value'] = predictions
    input_data.to_csv("output.csv", index=False)
    print("Inference is completed, results saved to output.csv Enjoy! 😃")
