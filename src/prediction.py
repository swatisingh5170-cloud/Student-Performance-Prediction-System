
import joblib
import pandas as pd


MODEL_PATH = "models/student_performance_model.pkl"


def load_model():
    """Load the saved machine learning model."""

    return joblib.load(MODEL_PATH)


def predict_student_performance(student_data):
    """Predict the final grade of a student."""

    model = load_model()

    input_data = pd.DataFrame([student_data])

    prediction = model.predict(input_data)[0]

    # Final grade is on a 0–20 scale.
    prediction = max(0, min(20, prediction))

    return round(float(prediction), 2)
