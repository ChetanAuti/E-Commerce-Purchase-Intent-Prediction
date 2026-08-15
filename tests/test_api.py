from fastapi.testclient import TestClient

from src.api.app import app


client = TestClient(app)


def test_root_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "running"


def test_prediction_endpoint():

    payload = {
        "Administrative": 2,
        "Administrative_Duration": 30,
        "Informational": 0,
        "Informational_Duration": 0,
        "ProductRelated": 20,
        "ProductRelated_Duration": 400,
        "BounceRates": 0.02,
        "ExitRates": 0.05,
        "PageValues": 5,
        "SpecialDay": 0,
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "Month": "Feb",
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    data = response.json()

    assert "conversion_probability" in data
    assert "threshold" in data
    assert "prediction" in data
    assert "label" in data

    assert 0 <= data["conversion_probability"] <= 1
    assert data["prediction"] in [0, 1]