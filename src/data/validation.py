import pandas as pd


REQUIRED_COLUMNS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "Month",
    "VisitorType",
    "Weekend",
    "Converted",
]


def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Validate the dataset before it enters the ML pipeline.
    """

    errors = []

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        errors.append(
            f"Missing columns: {missing_columns}"
        )

    # Check duplicate rows
    duplicate_count = df.duplicated().sum()

    # Check missing values
    missing_values = df.isnull().sum().sum()

    # Check target column
    if "Converted" in df.columns:
        invalid_target = ~df["Converted"].isin([0, 1])

        if invalid_target.any():
            errors.append(
                "Converted must contain only 0 and 1."
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "missing_values": int(missing_values),
        "duplicate_rows": int(duplicate_count),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
    }