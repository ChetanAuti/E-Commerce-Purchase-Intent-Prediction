from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


# --------------------------------------------------
# App configuration
# --------------------------------------------------

app = FastAPI(
    title="E-Commerce Purchase Intent API",
    description="API for predicting e-commerce purchase intent.",
    version="1.0.0",
)


# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "gradient_boosting_pipeline.pkl"
)

THRESHOLD_PATH = (
    ROOT_DIR
    / "models"
    / "decision_threshold.pkl"
)


# --------------------------------------------------
# Load model
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

if THRESHOLD_PATH.exists():
    threshold = float(joblib.load(THRESHOLD_PATH))
else:
    threshold = 0.30


# --------------------------------------------------
# Request schema
# --------------------------------------------------

class PredictionInput(BaseModel):

    Administrative: float
    Administrative_Duration: float

    Informational: float
    Informational_Duration: float

    ProductRelated: float
    ProductRelated_Duration: float

    BounceRates: float
    ExitRates: float

    PageValues: float
    SpecialDay: float

    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int

    Month: str
    VisitorType: str
    Weekend: bool


# --------------------------------------------------
# Feature engineering
# --------------------------------------------------

def engineer_features(data: dict) -> dict:

    total_pages = (
        data["Administrative"]
        + data["Informational"]
        + data["ProductRelated"]
    )

    total_duration = (
        data["Administrative_Duration"]
        + data["Informational_Duration"]
        + data["ProductRelated_Duration"]
    )

    avg_time_per_page = (
        total_duration / total_pages
        if total_pages > 0
        else 0
    )

    product_page_ratio = (
        data["ProductRelated"] / total_pages
        if total_pages > 0
        else 0
    )

    data["TotalPages"] = total_pages
    data["TotalDuration"] = total_duration
    data["AvgTimePerPage"] = avg_time_per_page
    data["ProductPageRatio"] = product_page_ratio

    return data


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "message": "E-Commerce Purchase Intent API",
        "status": "running",
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(data: PredictionInput):

    input_data = data.model_dump()

    input_data = engineer_features(input_data)

    input_df = pd.DataFrame([input_data])

    probability = float(
        model.predict_proba(input_df)[0][1]
    )

    prediction = int(
        probability >= threshold
    )

    return {
        "conversion_probability": round(
            probability, 4
        ),
        "threshold": threshold,
        "prediction": prediction,
        "label": (
            "Likely to Convert"
            if prediction == 1
            else "Not Likely to Convert"
        ),
    }