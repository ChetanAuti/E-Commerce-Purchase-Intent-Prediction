# Model Documentation

## Model

Gradient Boosting Classifier

## Target

Converted

- 0 = Not Converted
- 1 = Converted

## Decision Threshold

0.30

## Explainability

SHAP is used for feature importance and prediction explanation.

LIME is included for local model explanations.

## Important Features

- PageValues
- ProductRelated
- ExitRates
- ProductRelated_Duration
- TotalPages
- AvgTimePerPage
- BounceRates

## Limitations

The model predicts statistical patterns in shopping sessions. It does not guarantee that a user will purchase.