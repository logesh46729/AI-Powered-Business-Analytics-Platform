# Assumptions and paper alignment

## Materials reviewed

The available presentation describes the project as **AI-Powered Business Analytics Platform** and specifies:

1. Data cleaning/preprocessing and EDA.
2. FT-Transformer for structured/tabular feature relationships.
3. XGBoost for additional structured-data patterns.
4. Stacking with Logistic Regression as meta-learner.
5. Out-of-fold predictions for stacking.
6. Classification evaluation and a business analytics dashboard.

The exact base-paper PDF was not present among the accessible files when this package was prepared. Therefore, it was not possible to verify every algorithm, hyperparameter, dataset detail, equation, or experimental protocol directly from the paper. This package follows the supplied PPT and the project description; it is not an exact reproduction of the paper authors' code or reported results.

## Implementation assumptions

- **Dataset:** IBM Telco Customer Churn sample CSV, because the PPT specifies customer churn but does not identify a local dataset file. It has 7,043 records and a binary `Churn` label.
- **Target:** `Churn`, converted from Yes/No to 1/0.
- **Identifier:** `customerID` is excluded from model features.
- **Split:** stratified 80/20 train/test split with fixed random seed 42.
- **OOF stacking:** three-fold stratified cross-validation on the training partition. Logistic Regression is trained on the out-of-fold probabilities from FT-Transformer and XGBoost.
- **FT-Transformer:** compact educational implementation with categorical embeddings, numeric feature tokens, Transformer encoder layers and a binary prediction head. It is conceptually aligned with feature-tokenization Transformers, but is not the official base-paper implementation.
- **XGBoost:** XGBClassifier with one-hot encoding for categorical features and imputation for missing values.
- **Metrics:** accuracy, precision, recall, F1, ROC-AUC, average precision (PR-AUC), Brier score, and confusion matrices.
- **Threshold:** 0.50 for the initial demonstration. Business threshold selection is not optimized in this package.
- **Dashboard:** Streamlit; this is a practical implementation choice because the PPT names a business intelligence/visualization tool but does not mandate a particular one.
- **Synthetic fallback:** generated only if the dataset download fails. Scores from synthetic data must not be represented as research results.

## Simplifications for the one-week deadline

- The code uses one standard public churn dataset instead of attempting to reproduce every dataset mentioned in related literature.
- The FT-Transformer is compact to support CPU training. Its depth, width and epoch count are intentionally modest.
- The pipeline does not claim exact reproduction of the base paper's 5x5 cross-validation or paper-specific reported metrics.
- The dashboard provides risk summaries and predictions, but causal analysis and personalized retention optimization are left as future work.
- Federated learning, SHAP/LIME, forecasting models and supply-chain optimization methods in the literature-survey papers are not included, because they are not part of the core churn pipeline shown in the project's proposed system.

## Research integrity

Report the actual dataset source, code version, split protocol and results from your own run. Do not copy the base paper's scores as your own. Compare the FT-Transformer, XGBoost and stacking model on the same held-out test set. If the stacking ensemble does not outperform a base model, report that result honestly.
