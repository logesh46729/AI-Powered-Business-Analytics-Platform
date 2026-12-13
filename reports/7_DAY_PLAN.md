# Seven-day completion plan

## Day 1 — Environment and data
- Create Python 3.11 virtual environment and install dependencies.
- Download the IBM CSV; inspect rows, columns, target distribution and data-quality issues.
- Confirm project scope and base-paper methodology with the actual PDF.

## Day 2 — Preprocessing and EDA
- Validate target encoding, TotalCharges conversion and identifier exclusion.
- Generate churn distribution and churn-by-contract charts.
- Confirm train/test split and document leakage prevention.

## Day 3 — XGBoost baseline
- Run XGBoost pipeline and verify predictions/metrics.
- Record initial baseline metrics and confusion matrix.
- Fix schema and missing-value issues before adding complexity.

## Day 4 — FT-Transformer
- Run the compact FT-Transformer implementation.
- Adjust epochs/batch size if CPU training is too slow.
- Check probability output, class imbalance handling and repeatability.

## Day 5 — Stacking and evaluation
- Run OOF predictions and train Logistic Regression meta-learner.
- Compare both base models and stack on the same test set.
- Confirm no test data is used in training, preprocessing or tuning.

## Day 6 — Dashboard and report
- Launch Streamlit dashboard and test CSV upload/prediction.
- Export metrics, charts and predictions.
- Draft report, methodology, limitations, and presentation summary.

## Day 7 — Final validation and submission
- Re-run from a clean environment using README instructions.
- Verify every file, output and screenshot; prepare demo data and backup screenshots.
- Update report with actual results, cite sources and rehearse the viva.

**Priority rule:** if time becomes short, first ensure data loading, XGBoost, metrics and dashboard run. Keep FT-Transformer and stacking in the package as required by the proposed method, but do not hide failed runs or substitute synthetic metrics as real results.
