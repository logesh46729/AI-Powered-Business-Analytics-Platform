# Presentation-ready summary bullets

## Problem
- Businesses collect customer data but need a systematic way to identify customers at risk of leaving.
- Manual analysis and isolated models may provide limited support for retention decisions.

## Proposed solution
- AI-Powered Business Analytics Platform for customer churn analysis and prediction.
- Data cleaning and EDA reveal data quality issues and churn patterns.
- FT-Transformer models relationships among tabular features.
- XGBoost learns nonlinear decision rules from structured customer data.
- Logistic Regression combines out-of-fold base-model probabilities in a stacking ensemble.
- Evaluation uses accuracy, precision, recall, F1, ROC-AUC, PR-AUC and confusion matrices.
- Streamlit dashboard presents model comparisons, churn trends and customer-level scores.

## Key implementation points
- Dataset: IBM Telco Customer Churn sample (downloaded on first run), with synthetic demo fallback only if download fails.
- Test split: stratified 80/20.
- Stacking: 3-fold out-of-fold predictions on training data.
- Results are produced locally; no accuracy improvement is assumed in advance.

## Limitations
- Performance depends on data quality and representativeness.
- A snapshot dataset does not prove causation or guarantee future churn.
- FT-Transformer training can be slower than tree-based baselines.
- Retention recommendations and live model monitoring are future enhancements.

## Conclusion
- The system integrates customer-data preparation, machine learning, evaluation and visualization.
- It is intended to support—not replace—business judgement in customer-retention decisions.
