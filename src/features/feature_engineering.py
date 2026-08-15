import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create behavioral features used by the model.
    """

    df = df.copy()

    # Total number of pages viewed
    df["TotalPages"] = (
        df["Administrative"]
        + df["Informational"]
        + df["ProductRelated"]
    )

    # Total time spent on pages
    df["TotalDuration"] = (
        df["Administrative_Duration"]
        + df["Informational_Duration"]
        + df["ProductRelated_Duration"]
    )

    # Average time spent per page
    df["AvgTimePerPage"] = (
        df["TotalDuration"]
        / df["TotalPages"].replace(0, 1)
    )

    # Proportion of product-related pages
    df["ProductPageRatio"] = (
        df["ProductRelated"]
        / df["TotalPages"].replace(0, 1)
    )

    return df