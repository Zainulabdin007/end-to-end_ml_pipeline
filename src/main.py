# src/main.py
import pandas as pd
from .preprocess import build_preprocessor
from .train import train_and_log_model

# Load dataset
url = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
df = pd.read_csv(url)

# Drop rows with missing target
df = df.dropna(subset=["median_house_value"])

# Split features & target
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# Only use numeric features
numeric_features = ["longitude", "latitude", "housing_median_age", "total_rooms", 
                    "total_bedrooms", "population", "households", "median_income"]

X = X[numeric_features]

# Split into train/test
from sklearn.model_selection import train_test_split
xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessing
preprocessor, numerical_features = build_preprocessor()

# Train, log, export
model, rmse = train_and_log_model(xtrain, ytrain, xtest, ytest, preprocessor, numerical_features)

print(f"Best RMSE: {rmse}")
