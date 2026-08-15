import pandas as pd
import shap


def create_shap_explainer(model):
    """
    Create a SHAP explainer for the trained model.
    """

    return shap.Explainer(
        model.predict_proba
    )


def get_shap_values(explainer, X):
    """
    Calculate SHAP values for the given input data.
    """

    return explainer(X)


def get_feature_importance(
    shap_values,
    feature_names,
    top_n=10
):
    """
    Return top features based on mean absolute SHAP value.
    """

    values = shap_values.values

    # Binary classification:
    # (samples, features, classes)
    if values.ndim == 3:
        values = values[:, :, 1]

    mean_abs_shap = abs(values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": mean_abs_shap
    })

    importance_df = importance_df.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    return importance_df.head(top_n)