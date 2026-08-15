# 🛒 E-Commerce Purchase-Intent Prediction

### With Explainable AI and a Real-Time Dashboard

An end-to-end Machine Learning project that predicts whether an e-commerce website session is likely to result in a purchase/conversion.

## 🎯 Project Objective

The main objective is to predict the purchase intent of an online shopping session using behavioral and session-related features.

The target variable is `Converted`:
- `0` → Not Converted
- `1` → Converted

The project also focuses on understanding which features have the strongest influence on model predictions using Explainable AI.

## 📊 Dataset

The dataset contains:
- 12,000 sessions
- 18 original columns
- 17 input features
- 1 target variable

It includes administrative activity, informational pages, product-related pages, time spent, bounce rate, exit rate, page values, visitor type, traffic type, browser, operating system, region, month, and weekend activity.

### Target Distribution

| Target | Meaning | Percentage |
|---|---|---:|
| 0 | Not Converted | 84.28% |
| 1 | Converted | 15.72% |

## ⚙️ Feature Engineering

Four behavioral features were created:
- `TotalPages`
- `TotalDuration`
- `AvgTimePerPage`
- `ProductPageRatio`

```text
TotalPages = Administrative + Informational + ProductRelated
TotalDuration = Administrative_Duration + Informational_Duration + ProductRelated_Duration
AvgTimePerPage = TotalDuration / TotalPages
ProductPageRatio = ProductRelated / TotalPages
```

After feature engineering, the dataset contains 21 final features.

## 🔍 Exploratory Data Analysis

EDA covered dataset structure, data types, missing values, duplicates, target distribution, numerical distributions, outliers, correlations, and relationships between user behavior and conversion.

Important behavioral features include `PageValues`, `ProductRelated`, `ProductRelated_Duration`, `ExitRates`, and `BounceRates`.

## 🧹 Data Preprocessing

An 80/20 stratified train-test split was used.

- Numerical features → `StandardScaler`
- Categorical features → `OneHotEncoder(handle_unknown="ignore")`

Preprocessing was combined with the model inside a Scikit-learn Pipeline.

## 🤖 Machine Learning Models

Models compared:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- CatBoost

Models were evaluated using 5-fold Stratified Cross-Validation. F1 Score was the primary model-selection metric because the target is imbalanced.

## 🏆 Best Model

### Gradient Boosting Classifier

| Metric | Score |
|---|---:|
| Accuracy | 93.50% |
| Precision | 80.61% |
| Recall | 77.19% |
| F1 Score | 78.86% |
| ROC-AUC | 97.13% |

## ⚖️ Decision Threshold Optimization

Different thresholds were evaluated using precision, recall, and F1-score.

**Deployment threshold: `0.30`**

A probability greater than or equal to 0.30 is classified as `Likely to Convert`.

## 🔍 Explainable AI — SHAP

SHAP was used to understand feature importance and model behavior.

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | PageValues | 2.412730 |
| 2 | ProductRelated | 0.147944 |
| 3 | ExitRates | 0.103455 |
| 4 | ProductRelated_Duration | 0.088479 |
| 5 | TotalPages | 0.070169 |
| 6 | AvgTimePerPage | 0.043630 |
| 7 | BounceRates | 0.026255 |
| 8 | Informational_Duration | 0.024255 |
| 9 | Browser | 0.019112 |
| 10 | Administrative_Duration | 0.019068 |

`PageValues` was the most influential feature in the model-wide SHAP analysis.

## 🖥️ Streamlit Real-Time Dashboard

The dashboard provides session input, automatic feature engineering, conversion probability, purchase-intent prediction, decision threshold, SHAP explanation, latest prediction information, and session prediction history.

Run:

```bash
python -m streamlit run app.py
```

Dashboard: `http://localhost:8501`

## 🔌 FastAPI Prediction API

Run:

```bash
python -m uvicorn src.api.app:app --reload
```

API: `http://127.0.0.1:8000`

Swagger: `http://127.0.0.1:8000/docs`

### Endpoint

`POST /predict`

Example response:

```json
{
  "conversion_probability": 0.02,
  "threshold": 0.3,
  "prediction": 0,
  "label": "Not Likely to Convert"
}
```

## 🔮 Prediction Workflow

```text
User Session Data
       ↓
Feature Engineering
       ↓
Preprocessing Pipeline
       ↓
Gradient Boosting Model
       ↓
Conversion Probability
       ↓
Decision Threshold (0.30)
       ↓
Purchase Intent Prediction
```

## 💾 Model Saving

```text
models/
├── gradient_boosting_pipeline.pkl
├── decision_threshold.pkl
└── model_metadata.json
```

The saved pipeline contains preprocessing and the trained Gradient Boosting model, allowing the applications to load the model without retraining.

## 🧪 Testing

The project uses `pytest` for automated testing of API functionality, feature engineering, and model loading/prediction.

```bash
python -m pytest -v
```

Current local result: **5 passed**.

## 📁 Project Structure

```text
E-Commerce-Purchase-Intent-Prediction/
│
├── dataset/
│   ├── ecommerce_sessions.csv
│   └── data_dictionary.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_xai.ipynb
├── src/
│   ├── config/
│   ├── data/
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   ├── explain/
│   ├── api/
│   └── utils/
├── models/
│   ├── gradient_boosting_pipeline.pkl
│   ├── decision_threshold.pkl
│   └── model_metadata.json
├── tests/
│   ├── test_api.py
│   ├── test_features.py
│   └── test_model.py
├── dashboard/
├── docs/
│   ├── architecture.md
│   ├── api.md
│   ├── user_guide.md
│   └── model_documentation.md
├── docker/
│   ├── Dockerfile
│   └── Dockerfile.api
├── .github/
│   └── workflows/
│       └── tests.yml
├── .gitignore
├── .env.example
├── docker-compose.yml
├── requirements.txt
├── app.py
└── README.md
```

## 🛠️ Technologies Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, CatBoost, SHAP, Joblib, FastAPI, Streamlit, Pytest, Jupyter Notebook, GitHub Actions, and Docker.

## ▶️ How to Run

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Streamlit Dashboard

```bash
python -m streamlit run app.py
```

### FastAPI

Open another terminal:

```bash
python -m uvicorn src.api.app:app --reload
```

### Automated Tests

```bash
python -m pytest -v
```

## 🔄 CI/CD

GitHub Actions automatically runs the test suite when code is pushed or a pull request is created.

```text
Git Push / Pull Request
        ↓
GitHub Actions
        ↓
Setup Python
        ↓
Install Dependencies
        ↓
Run Pytest
        ↓
Test Result
```

## 📚 Documentation

Additional documentation is available in `docs/`:
- `architecture.md` → System architecture
- `api.md` → FastAPI API documentation
- `user_guide.md` → Application usage guide
- `model_documentation.md` → Model and explainability documentation

## 🚀 Key Highlights

- End-to-end Machine Learning workflow
- E-commerce purchase-intent prediction
- Behavioral feature engineering
- Imbalanced classification
- Multiple model comparison
- Stratified cross-validation
- Gradient Boosting
- Decision threshold optimization
- SHAP Explainable AI
- LIME support
- Model persistence
- FastAPI REST API
- Real-time Streamlit dashboard
- Automated testing with Pytest
- GitHub Actions CI/CD
- Production-oriented project structure
- Docker-ready architecture

## ⚠️ Limitations

- Model performance depends on the quality and representativeness of the training dataset.
- The target variable is imbalanced.
- Changing the decision threshold affects the precision-recall trade-off.
- SHAP explains model behavior and should not be interpreted as causal evidence.
- Real-world deployment requires continuous monitoring and periodic retraining.

## 🔮 Future Improvements

- Hyperparameter tuning
- Model calibration
- Model monitoring
- Data drift detection
- Cloud deployment
- Database integration
- Advanced SHAP visualizations
- Automated retraining pipeline
- Containerized deployment

## 📌 Final Summary

This project demonstrates a complete Machine Learning workflow for predicting e-commerce purchase intent from user session behavior.

```text
Data Analysis
     ↓
Feature Engineering
     ↓
Preprocessing
     ↓
Machine Learning
     ↓
Threshold Optimization
     ↓
Explainable AI
     ↓
FastAPI + Streamlit Deployment
     ↓
Automated Testing & CI/CD
```

The final Gradient Boosting model achieved an F1-score of 78.86% and ROC-AUC of 97.13%, with an optimized deployment threshold of 0.30.
