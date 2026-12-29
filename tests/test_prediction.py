
import pandas as pd

from src.prediction import load_model, predict_student_performance


def test_model_loads():
    model = load_model()
    assert model is not None


def test_prediction_is_within_valid_range():
    df = pd.read_csv("dataset/student-mat.csv", sep=";")

    sample = df.drop(columns=["G1", "G2", "G3"]).iloc[0].to_dict()

    prediction = predict_student_performance(sample)

    assert isinstance(prediction, float)
    assert 0 <= prediction <= 20
