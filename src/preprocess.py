# src/preprocess.py
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

def build_preprocessor():
    """
    Build a preprocessing pipeline for numeric features.
    Returns a ColumnTransformer with named columns.
    """
    numerical_features = ["longitude", "latitude", "housing_median_age", "total_rooms", 
                          "total_bedrooms", "population", "households", "median_income"]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features)
    ])

    return preprocessor, numerical_features
