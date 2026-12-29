
from src.data_preprocessing import (
    load_dataset,
    prepare_data,
    split_data
)

from src.model_training import (
    train_models,
    evaluate_model,
    cross_validate_models,
    save_model
)


def main():

    print("Loading student dataset...")

    df = load_dataset("dataset/student-mat.csv")

    print("Dataset loaded:", df.shape)

    X, y, preprocessor = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("\nRunning 5-fold cross-validation...")

    cv_results = cross_validate_models(
        X_train,
        y_train,
        preprocessor
    )

    print("\nCROSS-VALIDATION RESULTS")
    print(cv_results.to_string(index=False))

    best_index = cv_results["Mean MAE"].idxmin()
    best_name = cv_results.loc[best_index, "Model"]

    print("\nSelected model:", best_name)

    print("\nTraining models on training data...")

    models = train_models(
        X_train,
        y_train,
        preprocessor
    )

    best_model = models[best_name]

    print("\nFINAL TEST SET EVALUATION")

    final_results = evaluate_model(
        best_model,
        X_test,
        y_test
    )

    print(final_results)

    print("\nSaving selected model...")

    save_model(best_model)

    print("\nPROJECT MODEL TRAINING COMPLETED!")


if __name__ == "__main__":
    main()
