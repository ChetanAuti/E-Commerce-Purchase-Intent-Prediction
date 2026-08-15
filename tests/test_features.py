import pandas as pd

from src.features.feature_engineering import engineer_features


def test_feature_engineering():

    df = pd.DataFrame({
        "Administrative": [2],
        "Informational": [1],
        "ProductRelated": [20],
        "Administrative_Duration": [30],
        "Informational_Duration": [10],
        "ProductRelated_Duration": [400],
    })

    result = engineer_features(df)

    assert result["TotalPages"].iloc[0] == 23
    assert result["TotalDuration"].iloc[0] == 440
    assert result["AvgTimePerPage"].iloc[0] == 440 / 23
    assert result["ProductPageRatio"].iloc[0] == 20 / 23