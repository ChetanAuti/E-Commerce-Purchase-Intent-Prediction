import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def create_shap_explainer(model, X_sample=None):
    """
    Create a SHAP explainer for the trained model.
    Handles sklearn pipelines by using KernelExplainer as a fallback.
    
    Args:
        model: The trained model or pipeline
        X_sample: Optional background data for SHAP explanation (improves efficiency)
    
    Returns:
        A SHAP explainer object or None if initialization fails
    """
    try:
        # For sklearn pipelines with tree-based models, try TreeExplainer first
        if isinstance(model, Pipeline):
            # Get the final estimator from the pipeline
            final_estimator = model.named_steps.get('model') or model.steps[-1][1]
            
            # Check if it's a tree-based model
            if hasattr(final_estimator, 'n_estimators'):  # Ensemble methods
                try:
                    return shap.TreeExplainer(final_estimator)
                except Exception:
                    pass
        else:
            # If it's not a pipeline, try TreeExplainer directly
            try:
                return shap.TreeExplainer(model)
            except Exception:
                pass
        
        # Fall back to KernelExplainer which works with any model
        # but is slower
        if X_sample is None:
            # Create a simple synthetic background
            X_sample = pd.DataFrame(0, index=range(100), 
                                   columns=range(model.predict_proba(pd.DataFrame([[0]]*20)).shape[1]))
        
        def predict_fn(X):
            # Handle both array and dataframe inputs
            if not isinstance(X, pd.DataFrame):
                X = pd.DataFrame(X)
            return model.predict_proba(X)
        
        # KernelExplainer is model-agnostic and works with any predict function
        return shap.KernelExplainer(predict_fn, shap.sample(X_sample, 50))
        
    except Exception as e:
        raise RuntimeError(f"Could not initialize SHAP explainer: {str(e)}")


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