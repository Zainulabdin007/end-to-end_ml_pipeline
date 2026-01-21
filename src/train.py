# src/train.py
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import mlflow
import mlflow.sklearn

def train_and_log_model(xtrain, ytrain, xtest, ytest, preprocessor, numerical_features):
    """
    Train a Random Forest with GridSearch, log with MLflow, export to ONNX.
    """
    # Build pipeline
    from sklearn.pipeline import Pipeline
    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(random_state=42))
    ])

    # Hyperparameter tuning
    param_grid = {
        "regressor__n_estimators": [50, 100, 200],
        "regressor__max_depth": [None, 5, 10]
    }

    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, n_jobs=-1, scoring="neg_mean_squared_error")
    grid_search.fit(xtrain, ytrain)

    best_model = grid_search.best_estimator_

    # Evaluate RMSE
    from .evaluate import evaluate_model
    rmse = evaluate_model(best_model, xtest, ytest)

    # MLflow logging
    with mlflow.start_run():
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metric("rmse", rmse)
        mlflow.sklearn.log_model(best_model, "random_forest_model")

    # ONNX conversion
    # For ColumnTransformer with named columns, each column needs its own input
    initial_types = [(name, FloatTensorType([None, 1])) for name in numerical_features]
    onnx_model = convert_sklearn(best_model, initial_types=initial_types)
    with open("random_forest_model.onnx", "wb") as f:
        f.write(onnx_model.SerializeToString())

    print("MLflow logs saved, ONNX model exported as 'random_forest_model.onnx'")

    return best_model, rmse
