from pathlib import Path
import joblib


def test_model_exists():

    model_path = (
        Path(__file__).resolve().parents[1]
        / "models"
        / "gradient_boosting_pipeline.pkl"
    )

    assert model_path.exists()


def test_model_can_load():

    model_path = (
        Path(__file__).resolve().parents[1]
        / "models"
        / "gradient_boosting_pipeline.pkl"
    )

    model = joblib.load(model_path)

    assert model is not None
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")