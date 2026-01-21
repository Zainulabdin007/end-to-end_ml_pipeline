# End-to-End ML Pipeline

A complete machine learning pipeline for housing price prediction using the California Housing dataset.

## Features

- **Data Preprocessing**: Handles missing values and scales features
- **Model Training**: Random Forest Regressor with GridSearchCV for hyperparameter tuning
- **Model Evaluation**: RMSE calculation and prediction visualization
- **MLflow Integration**: Logs metrics, parameters, and model artifacts
- **ONNX Export**: Converts trained model to ONNX format for deployment

## Project Structure

```
src/
├── main.py          # Main entry point
├── preprocess.py    # Data preprocessing pipeline
├── train.py         # Model training and MLflow logging
└── evaluate.py      # Model evaluation
```

## Installation

```bash
pip install pandas scikit-learn mlflow skl2onnx numpy
```

## Usage

```bash
python -m src.main
```

## Output

- Trained model logged to MLflow
- ONNX model exported as `random_forest_model.onnx`
- RMSE metric displayed in console
