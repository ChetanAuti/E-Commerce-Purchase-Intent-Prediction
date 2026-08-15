# System Architecture

## Overview

The E-Commerce Purchase-Intent Prediction system consists of:

1. Data and preprocessing layer
2. Feature engineering
3. Machine learning model
4. Explainable AI
5. FastAPI prediction API
6. Streamlit dashboard
7. Automated testing
8. CI/CD

## Flow

User Input
   ↓
Streamlit Dashboard
   ↓
Feature Engineering
   ↓
Preprocessing Pipeline
   ↓
Gradient Boosting Model
   ↓
Conversion Probability
   ↓
Decision Threshold
   ↓
Prediction
   ↓
SHAP / LIME Explanation

## API Flow

Client
   ↓
FastAPI
   ↓
Validation
   ↓
Feature Engineering
   ↓
Saved ML Pipeline
   ↓
Prediction Response