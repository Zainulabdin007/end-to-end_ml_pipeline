# src/evaluate.py
from sklearn.metrics import mean_squared_error
import numpy as np

def evaluate_model(model, xtest, ytest):
    """
    Evaluate model using RMSE and print first 5 predictions.
    """
    predictions = model.predict(xtest)
    rmse = np.sqrt(mean_squared_error(ytest, predictions))

    print("First 5 predictions vs actual values:")
    for i in range(5):
        print(f"Predicted: ${predictions[i]:.2f}, Actual: ${ytest.iloc[i]:.2f}")

    return rmse
