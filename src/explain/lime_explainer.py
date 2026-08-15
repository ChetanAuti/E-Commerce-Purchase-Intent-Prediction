import numpy as np
import pandas as pd

from lime.lime_tabular import LimeTabularExplainer


def create_lime_explainer(
    X_train,
    feature_names,
    class_names=None,
):
    """
    Create a LIME tabular explainer.

    X_train should contain the same feature representation
    used by the model for prediction.
    """

    if class_names is None:
        class_names = [
            "Not Converted",
            "Converted",
        ]

    return LimeTabularExplainer(
        training_data=np.asarray(X_train),
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )


def explain_prediction(
    explainer,
    input_data,
    predict_function,
    num_features=10,
):
    """
    Generate a local LIME explanation for one prediction.
    """

    input_array = np.asarray(input_data).reshape(-1)

    explanation = explainer.explain_instance(
        input_array,
        predict_function,
        num_features=num_features,
    )

    explanation_df = pd.DataFrame(
        explanation.as_list(),
        columns=[
            "Feature",
            "LIME_Weight",
        ],
    )

    return explanation_df
