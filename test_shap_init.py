"""
Quick test to diagnose SHAP initialization issues with updated approach
"""
import sys
import pandas as pd
import numpy as np
import joblib
import traceback

try:
    import shap
    print("✓ SHAP imported successfully")
except ImportError as e:
    print(f"✗ Failed to import SHAP: {e}")
    sys.exit(1)

# Load the model
try:
    model = joblib.load("./models/gradient_boosting_pipeline.pkl")
    print(f"✓ Model loaded successfully: {type(model)}")
except Exception as e:
    print(f"✗ Failed to load model: {e}")
    sys.exit(1)

# Load sample data
try:
    X_test = pd.read_csv("./datasets/X_test_engineered.csv")
    print(f"✓ Test data loaded: shape {X_test.shape}")
except Exception as e:
    print(f"✗ Failed to load test data: {e}")
    sys.exit(1)

# Test basic prediction
try:
    sample = X_test.iloc[[0]]
    pred = model.predict_proba(sample)
    print(f"✓ Model prediction works: {pred[0][1]:.4f}")
except Exception as e:
    print(f"✗ Model prediction failed: {e}")
    sys.exit(1)

# Test FINAL APPROACH: TreeExplainer with preprocessing
print("\n--- Testing Final Approach: TreeExplainer with Preprocessing ---")
try:
    from sklearn.pipeline import Pipeline
    
    # Extract components
    final_estimator = model.named_steps.get('model') or model.steps[-1][1]
    preprocessor = model.named_steps.get('preprocessor') or model[:-1]
    
    print(f"  Final estimator: {type(final_estimator).__name__}")
    print(f"  Preprocessor type: {type(preprocessor).__name__}")
    
    # Preprocess sample
    X_processed = preprocessor.transform(sample)
    X_processed_df = pd.DataFrame(X_processed)
    
    print(f"✓ Data preprocessed: shape {X_processed_df.shape}")
    
    # Create TreeExplainer
    explainer = shap.TreeExplainer(final_estimator)
    print("✓ TreeExplainer created")
    
    # Compute SHAP values
    shap_values = explainer(X_processed_df)
    values = shap_values.values
    
    print(f"✓ SHAP values computed: shape {values.shape}")
    
    # Extract for binary classification
    if values.ndim == 3:
        values = values[0, :, 1]
    else:
        values = values[0]
    
    print(f"✓ Values extracted: shape {values.shape}")
    
    # Show top contributors
    top_indices = np.argsort(np.abs(values))[-5:][::-1]
    print(f"\nTop 5 contributing features (by absolute SHAP value):")
    for idx in top_indices:
        print(f"  Feature {idx}: SHAP value = {values[idx]:.6f}")
    
    print("\n✅ SHAP explainer working correctly!")
    
except Exception as e:
    print(f"✗ Failed: {e}")
    traceback.print_exc()
    sys.exit(1)

