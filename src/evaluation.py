
import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.data_preprocessing import (
    load_dataset,
    prepare_data,
    split_data
)

from src.prediction import load_model
from src.model_training import (
    train_models,
    evaluate_model,
    cross_validate_models
)

def evaluate_saved_model():

    # Load dataset
    df = load_dataset("dataset/student-mat.csv")

    # Prepare data
    X, y, preprocessor = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    # Load saved model
    model = load_model()

    # Predict test data
    predictions = model.predict(X_test)

    # Evaluation metrics
    metrics = {
        "MAE": round(
            mean_absolute_error(y_test, predictions), 3
        ),
        "RMSE": round(
            float(np.sqrt(mean_squared_error(y_test, predictions))), 3
        ),
        "R2 Score": round(
            r2_score(y_test, predictions), 3
        )
    }

    # Extract feature importance
    trained_model = model.named_steps["model"]

    if hasattr(trained_model, "feature_importances_"):

        feature_names = (
            model.named_steps["preprocessor"].get_feature_names_out()
        )

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": trained_model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(10)

    else:
        importance_df = pd.DataFrame(
            columns=["Feature", "Importance"]
        )

    return metrics, importance_df


def evaluate_model_comparison():

    # Load dataset
    df = load_dataset("dataset/student-mat.csv")

    # Prepare training and testing data
    X, y, preprocessor = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    # Train both models
    models = train_models(
        X_train,
        y_train,
        preprocessor
    )

    comparison_results = []

    # Evaluate each model
    for name, model in models.items():

        results = evaluate_model(
            model,
            X_test,
            y_test
        )

        comparison_results.append({
            "Model": name,
            "MAE": results["MAE"],
            "RMSE": results["RMSE"],
            "R2 Score": results["R2 Score"]
        })

    comparison_df = pd.DataFrame(comparison_results)

    return comparison_df
def evaluate_cross_validation():

    df = load_dataset("dataset/student-mat.csv")

    X, y, preprocessor = prepare_data(df)

    # Use only training data for cross-validation
    X_train, X_test, y_train, y_test = split_data(X, y)

    results = cross_validate_models(
        X_train,
        y_train,
        preprocessor
    )

    return results