# User Guide

## Streamlit Dashboard

Run:

python -m streamlit run app.py

The dashboard allows users to enter shopping-session information and receive:

- Conversion probability
- Purchase-intent prediction
- Decision threshold
- SHAP-based explanation
- Prediction history

## FastAPI

Run:

python -m uvicorn src.api.app:app --reload

Open:

http://127.0.0.1:8000/docs