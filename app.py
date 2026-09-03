"""
E-Commerce Purchase-Intent Prediction with Explainable AI and a Real-Time Dashboard
=====================================================================================

Run with:
    streamlit run app.py

This app loads a pre-trained Gradient Boosting pipeline (which already contains
all preprocessing steps), collects raw user input, reproduces the exact
engineered features used during training, and returns a purchase-intent
prediction along with a SHAP-based explanation and a live session dashboard.
"""

import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import streamlit as st

# SHAP is optional at import time — if it is not installed / fails to load,
# the app should still run and simply skip the explainability section.
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# --------------------------------------------------------------------------- #
# Paths & constants
# --------------------------------------------------------------------------- #

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "gradient_boosting_pipeline.pkl"
THRESHOLD_PATH = ROOT_DIR / "models" / "decision_threshold.pkl"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"

DEFAULT_THRESHOLD = 0.30  # fallback only, used if threshold file is missing
TARGET_COLUMN = "Converted"

NUMERICAL_FEATURES = [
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
    "TotalPages",
    "TotalDuration",
    "AvgTimePerPage",
    "ProductPageRatio",
]

CATEGORICAL_FEATURES = ["Month", "VisitorType", "Weekend"]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

ENGINEERED_FEATURES = ["TotalPages", "TotalDuration", "AvgTimePerPage", "ProductPageRatio"]

TOP_SHAP_FEATURES = [
    "PageValues",
    "ProductRelated",
    "ExitRates",
    "ProductRelated_Duration",
    "TotalPages",
    "AvgTimePerPage",
    "BounceRates",
    "Informational_Duration",
    "Browser",
    "Administrative_Duration",
]

MONTH_OPTIONS = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPE_OPTIONS = ["Returning_Visitor", "New_Visitor", "Other"]


# --------------------------------------------------------------------------- #
# Resource loading (cached so the model is only loaded once per session)
# --------------------------------------------------------------------------- #

@st.cache_resource(show_spinner="Loading trained pipeline...")
def load_model():
    """Load the saved preprocessing + Gradient Boosting pipeline."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner="Loading decision threshold...")
def load_threshold():
    """Load the saved, optimized decision threshold."""
    if not THRESHOLD_PATH.exists():
        return None
    threshold = joblib.load(THRESHOLD_PATH)
    # Threshold may have been saved as a plain float or a numpy scalar
    return float(threshold)


@st.cache_resource(show_spinner=False)
def load_metadata():
    """Load optional model metadata (non-critical if missing)."""
    if not METADATA_PATH.exists():
        return {}
    try:
        with open(METADATA_PATH, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


# --------------------------------------------------------------------------- #
# Feature engineering (must mirror training-time logic exactly)
# --------------------------------------------------------------------------- #

def engineer_features(raw_inputs: dict) -> dict:
    """
    Reproduce the engineered features exactly as they were derived during
    training:

    - TotalPages         = Administrative + Informational + ProductRelated
    - TotalDuration       = Administrative_Duration + Informational_Duration
                             + ProductRelated_Duration
    - AvgTimePerPage      = TotalDuration / TotalPages (0 if TotalPages == 0)
    - ProductPageRatio    = ProductRelated / TotalPages (0 if TotalPages == 0)
    """
    total_pages = (
        raw_inputs["Administrative"]
        + raw_inputs["Informational"]
        + raw_inputs["ProductRelated"]
    )
    total_duration = (
        raw_inputs["Administrative_Duration"]
        + raw_inputs["Informational_Duration"]
        + raw_inputs["ProductRelated_Duration"]
    )
    avg_time_per_page = total_duration / total_pages if total_pages > 0 else 0.0
    product_page_ratio = raw_inputs["ProductRelated"] / total_pages if total_pages > 0 else 0.0

    return {
        "TotalPages": total_pages,
        "TotalDuration": total_duration,
        "AvgTimePerPage": avg_time_per_page,
        "ProductPageRatio": product_page_ratio,
    }


def build_input_dataframe(raw_inputs: dict) -> pd.DataFrame:
    """Assemble the final single-row DataFrame with exactly the required
    feature names, in the order the pipeline expects."""
    engineered = engineer_features(raw_inputs)
    full_record = {**raw_inputs, **engineered}

    # Keep only the columns the model was trained on, in the correct order.
    ordered_record = {feature: full_record[feature] for feature in ALL_FEATURES}
    return pd.DataFrame([ordered_record])


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #

def run_prediction(model, threshold: float, input_df: pd.DataFrame) -> dict:
    """Run the pipeline's predict_proba and apply the custom threshold."""
    probability = float(model.predict_proba(input_df)[0][1])
    prediction = 1 if probability >= threshold else 0
    return {
        "probability": probability,
        "prediction": prediction,
        "label": "Likely to Convert" if prediction == 1 else "Not Likely to Convert",
    }


# --------------------------------------------------------------------------- #
# Explainability (SHAP)
# --------------------------------------------------------------------------- #

@st.cache_resource(show_spinner=False)
def get_shap_explainer(_model):
    """Build a SHAP explainer for the trained pipeline (cached across runs)."""
    if not SHAP_AVAILABLE:
        return None
    
    try:
        from sklearn.pipeline import Pipeline
        
        # Extract the Gradient Boosting estimator from the pipeline
        if isinstance(_model, Pipeline):
            final_estimator = _model.named_steps.get('model') or _model.steps[-1][1]
            preprocessor = _model.named_steps.get('preprocessor') or _model[:-1]
            
            # Use TreeExplainer which works well with tree-based models
            explainer = shap.TreeExplainer(final_estimator)
            
            # Store preprocessor reference for later use
            explainer._preprocessor = preprocessor
            explainer._is_pipeline = True
            return explainer
        else:
            # Fallback for non-pipeline models
            try:
                return shap.TreeExplainer(_model)
            except Exception:
                return None
                
    except Exception:
        return None


def render_explainability_section(model, input_df: pd.DataFrame):
    st.subheader("🔍 Explainable AI — Why This Prediction?")

    st.info(
        "The features below had the strongest influence on the model's "
        "predictions overall, based on SHAP analysis performed during model "
        "development. This reflects statistical association learned by the "
        "model, not a causal relationship."
    )

    st.markdown("**Top influential features (model-wide, from SHAP analysis):**")
    shap_rank_df = pd.DataFrame({
        "Rank": range(1, len(TOP_SHAP_FEATURES) + 1),
        "Feature": TOP_SHAP_FEATURES,
    })
    st.dataframe(shap_rank_df, hide_index=True, use_container_width=True)

    if not SHAP_AVAILABLE:
        st.warning(
            "The `shap` library is not installed, so a per-prediction SHAP "
            "breakdown cannot be computed. Install it with `pip install shap` "
            "to enable this feature. The model-wide feature ranking above is "
            "still shown."
        )
        return

    try:
        explainer = get_shap_explainer(model)
        if explainer is None:
            st.warning("SHAP explainer could not be initialized for this pipeline.")
            return

        with st.spinner("Computing SHAP values for this prediction..."):
            # Check if we need to preprocess the data for TreeExplainer
            if hasattr(explainer, '_is_pipeline') and explainer._is_pipeline:
                # Preprocess the input using the pipeline's preprocessor
                X_processed = explainer._preprocessor.transform(input_df)
                # Convert to DataFrame for TreeExplainer
                X_processed_df = pd.DataFrame(X_processed)
                shap_values = explainer(X_processed_df)
            else:
                # For non-pipeline models, use raw input
                shap_values = explainer(input_df)

        # Handle binary classification output shape
        values = shap_values.values
        if values.ndim == 3:
            # Shape (n_samples, n_features, n_classes)
            values = values[0, :, 1]  # contribution toward the "Converted" class
        else:
            # Shape (n_samples, n_features)
            values = values[0]

        # Map preprocessed feature SHAP values back to original features
        # The preprocessor transforms expand categorical features, so we need to map them back
        shap_contributions = {}
        
        if hasattr(explainer, '_is_pipeline') and explainer._is_pipeline:
            # Get the column transformer from preprocessor
            preprocessor = explainer._preprocessor
            
            # For numerical features, SHAP values map directly
            numerical_cols = NUMERICAL_FEATURES
            for i, feature in enumerate(numerical_cols):
                if i < len(values):
                    shap_contributions[feature] = values[i]
            
            # For categorical features, sum their one-hot encoded contributions
            categorical_cols = CATEGORICAL_FEATURES
            categorical_start_idx = len(numerical_cols)
            
            # Count expected one-hot features per categorical column
            # Month (12), VisitorType (3), Weekend (2) = 17 total
            month_features = 12
            visitor_type_features = 3
            weekend_features = 1  # Binary
            
            month_end = categorical_start_idx + month_features
            visitor_end = month_end + visitor_type_features
            weekend_end = visitor_end + weekend_features
            
            # Sum one-hot contributions
            shap_contributions['Month'] = float(np.sum(values[categorical_start_idx:month_end]))
            shap_contributions['VisitorType'] = float(np.sum(values[month_end:visitor_end]))
            shap_contributions['Weekend'] = float(values[visitor_end]) if visitor_end < len(values) else 0.0
        else:
            # For non-pipeline models, map directly
            for i, feature in enumerate(ALL_FEATURES):
                if i < len(values):
                    shap_contributions[feature] = values[i]

        contrib_df = pd.DataFrame({
            "Feature": list(shap_contributions.keys()),
            "Input Value": [input_df[f].iloc[0] if f in input_df.columns else "N/A" 
                           for f in shap_contributions.keys()],
            "SHAP Contribution": list(shap_contributions.values()),
        }).sort_values("SHAP Contribution", key=abs, ascending=False)

        st.markdown("**Feature contributions for this specific prediction:**")
        st.dataframe(
            contrib_df.head(10).style.format({"SHAP Contribution": "{:.4f}"}),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Positive values push the prediction toward 'Likely to Convert'; "
            "negative values push it toward 'Not Likely to Convert'."
        )
    except Exception as exc:
        st.warning(f"SHAP explanation could not be generated for this input: {exc}")


# --------------------------------------------------------------------------- #
# Sidebar / Real-time dashboard
# --------------------------------------------------------------------------- #

def render_sidebar_dashboard(metadata: dict, threshold: float, latest_result: dict | None):
    st.sidebar.header("📊 Live Model Dashboard")

    st.sidebar.markdown("**Model**")
    st.sidebar.write(metadata.get("model_name", "Gradient Boosting Classifier"))

    st.sidebar.markdown("**Target Variable**")
    st.sidebar.write(f"`{TARGET_COLUMN}` (0 = Not Converted, 1 = Converted)")

    st.sidebar.markdown("**Decision Threshold**")
    st.sidebar.write(f"{threshold:.2f} ({threshold * 100:.0f}%)")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Latest Prediction**")
    if latest_result is not None:
        st.sidebar.metric("Conversion Probability", f"{latest_result['probability'] * 100:.2f}%")
        st.sidebar.write(f"Prediction: **{latest_result['label']}**")
    else:
        st.sidebar.caption("No prediction made yet this session.")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Top Model Features**")
    for i, feature in enumerate(TOP_SHAP_FEATURES[:5], start=1):
        st.sidebar.caption(f"{i}. {feature}")


def render_prediction_history():
    st.subheader("🕒 Session Prediction History")
    if len(st.session_state.history) == 0:
        st.caption("No predictions made yet this session. Run a prediction to see it logged here.")
        return

    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, hide_index=True, use_container_width=True)


# --------------------------------------------------------------------------- #
# Input form
# --------------------------------------------------------------------------- #

def collect_user_inputs() -> dict:
    raw_inputs = {}

    st.subheader("1️⃣ Administrative & Informational Activity")
    col1, col2 = st.columns(2)
    with col1:
        raw_inputs["Administrative"] = st.number_input(
            "Administrative Pages Viewed", min_value=0, max_value=100, value=2, step=1
        )
        raw_inputs["Informational"] = st.number_input(
            "Informational Pages Viewed", min_value=0, max_value=100, value=0, step=1
        )
    with col2:
        raw_inputs["Administrative_Duration"] = st.number_input(
            "Administrative Duration (seconds)", min_value=0.0, value=30.0, step=1.0
        )
        raw_inputs["Informational_Duration"] = st.number_input(
            "Informational Duration (seconds)", min_value=0.0, value=0.0, step=1.0
        )

    st.subheader("2️⃣ Product Browsing Behaviour")
    col1, col2 = st.columns(2)
    with col1:
        raw_inputs["ProductRelated"] = st.number_input(
            "Product-Related Pages Viewed", min_value=0, max_value=1000, value=20, step=1
        )
        raw_inputs["PageValues"] = st.number_input(
            "Page Values", min_value=0.0, value=5.0, step=0.1
        )
    with col2:
        raw_inputs["ProductRelated_Duration"] = st.number_input(
            "Product-Related Duration (seconds)", min_value=0.0, value=400.0, step=1.0
        )
        raw_inputs["BounceRates"] = st.number_input(
            "Bounce Rate", min_value=0.0, max_value=1.0, value=0.02, step=0.01, format="%.4f"
        )
        raw_inputs["ExitRates"] = st.number_input(
            "Exit Rate", min_value=0.0, max_value=1.0, value=0.05, step=0.01, format="%.4f"
        )

    st.subheader("3️⃣ Session Behaviour")
    st.caption(
        "TotalPages, TotalDuration, AvgTimePerPage and ProductPageRatio are "
        "calculated automatically from the values above, exactly as during "
        "feature engineering — no need to enter them manually."
    )
    raw_inputs["SpecialDay"] = st.slider(
        "Special Day Closeness (0 = not close to a special day, 1 = very close)",
        min_value=0.0, max_value=1.0, value=0.0, step=0.1,
    )

    engineered_preview = engineer_features(raw_inputs)
    preview_col1, preview_col2, preview_col3, preview_col4 = st.columns(4)
    preview_col1.metric("TotalPages", f"{engineered_preview['TotalPages']:.0f}")
    preview_col2.metric("TotalDuration", f"{engineered_preview['TotalDuration']:.1f}s")
    preview_col3.metric("AvgTimePerPage", f"{engineered_preview['AvgTimePerPage']:.2f}s")
    preview_col4.metric("ProductPageRatio", f"{engineered_preview['ProductPageRatio']:.2f}")

    st.subheader("4️⃣ User / Traffic Information")
    col1, col2 = st.columns(2)
    with col1:
        raw_inputs["OperatingSystems"] = st.number_input(
            "Operating System (code)", min_value=1, max_value=10, value=2, step=1
        )
        raw_inputs["Browser"] = st.number_input(
            "Browser (code)", min_value=1, max_value=15, value=2, step=1
        )
        raw_inputs["Region"] = st.number_input(
            "Region (code)", min_value=1, max_value=10, value=1, step=1
        )
        raw_inputs["TrafficType"] = st.number_input(
            "Traffic Type (code)", min_value=1, max_value=20, value=2, step=1
        )
    with col2:
        raw_inputs["Month"] = st.selectbox("Month", options=MONTH_OPTIONS, index=1)
        raw_inputs["VisitorType"] = st.selectbox("Visitor Type", options=VISITOR_TYPE_OPTIONS, index=0)
        raw_inputs["Weekend"] = st.checkbox("Session occurred on a weekend", value=False)

    return raw_inputs


def validate_inputs(raw_inputs: dict) -> list[str]:
    """Return a list of human-readable validation error messages, if any."""
    errors = []
    for field in [
        "Administrative", "Administrative_Duration", "Informational",
        "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
        "BounceRates", "ExitRates", "PageValues", "SpecialDay",
        "OperatingSystems", "Browser", "Region", "TrafficType",
    ]:
        value = raw_inputs.get(field)
        if value is None or (isinstance(value, (int, float)) and value < 0):
            errors.append(f"'{field}' must be a non-negative number.")

    if not (0.0 <= raw_inputs.get("BounceRates", 0) <= 1.0):
        errors.append("'BounceRates' must be between 0 and 1.")
    if not (0.0 <= raw_inputs.get("ExitRates", 0) <= 1.0):
        errors.append("'ExitRates' must be between 0 and 1.")
    if raw_inputs.get("Month") not in MONTH_OPTIONS:
        errors.append("'Month' must be a valid month.")
    if raw_inputs.get("VisitorType") not in VISITOR_TYPE_OPTIONS:
        errors.append("'VisitorType' must be a valid visitor type.")

    return errors


# --------------------------------------------------------------------------- #
# Main app
# --------------------------------------------------------------------------- #

def main():
    st.set_page_config(
        page_title="E-Commerce Purchase-Intent Prediction",
        page_icon="🛒",
        layout="wide",
    )

    st.title("🛒 E-Commerce Purchase-Intent Prediction")
    st.subheader("with Explainable AI and a Real-Time Dashboard")
    st.markdown(
        "Predict whether an online shopping session is likely to convert into "
        "a purchase, using a trained Gradient Boosting pipeline with an "
        "optimized decision threshold."
    )
    st.divider()

    # Initialize session-scoped prediction history
    if "history" not in st.session_state:
        st.session_state.history = []
    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None

    # --- Load resources with friendly error handling -------------------- #
    model = load_model()
    threshold = load_threshold()
    metadata = load_metadata()

    if model is None:
        st.error(
            f"❌ Model file not found at `{MODEL_PATH.relative_to(ROOT_DIR)}`. "
            "Please make sure the trained pipeline has been saved to the "
            "`models/` folder before running this app."
        )
        st.stop()

    if threshold is None:
        st.warning(
            f"⚠️ Decision threshold file not found at "
            f"`{THRESHOLD_PATH.relative_to(ROOT_DIR)}`. Falling back to the "
            f"default threshold of {DEFAULT_THRESHOLD:.2f}."
        )
        threshold = DEFAULT_THRESHOLD

    # --- Sidebar dashboard ------------------------------------------------ #
    render_sidebar_dashboard(metadata, threshold, st.session_state.latest_result)

    # --- Input form --------------------------------------------------- #
    raw_inputs = collect_user_inputs()

    st.divider()
    predict_clicked = st.button("🔮 Predict Purchase Intent", type="primary", use_container_width=True)

    if predict_clicked:
        errors = validate_inputs(raw_inputs)
        if errors:
            for err in errors:
                st.error(f"❌ {err}")
        else:
            try:
                input_df = build_input_dataframe(raw_inputs)
                result = run_prediction(model, threshold, input_df)
                st.session_state.latest_result = result

                # Log to session history
                st.session_state.history.append({
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Conversion Probability": f"{result['probability'] * 100:.2f}%",
                    "Prediction": result["label"],
                })

                st.divider()
                st.subheader("📈 Prediction Result")

                res_col1, res_col2, res_col3 = st.columns(3)
                res_col1.metric("Conversion Probability", f"{result['probability'] * 100:.2f}%")
                res_col2.metric("Decision Threshold", f"{threshold * 100:.0f}%")
                res_col3.metric("Prediction", result["label"])

                st.progress(min(max(result["probability"], 0.0), 1.0))

                if result["prediction"] == 1:
                    st.success(f"✅ {result['label']} (probability: {result['probability'] * 100:.2f}%)")
                else:
                    st.warning(f"⚠️ {result['label']} (probability: {result['probability'] * 100:.2f}%)")

                st.divider()
                render_explainability_section(model, input_df)

            except FileNotFoundError as e:
                st.error(f"❌ A required file could not be found: {e}")
            except (KeyError, ValueError) as e:
                st.error(f"❌ There was a problem with the input data: {e}")
            except Exception as e:
                st.error(f"❌ An unexpected error occurred while generating the prediction: {e}")

    st.divider()
    render_prediction_history()


if __name__ == "__main__":
    main()