# AI-Powered Business Analytics Platform

An end-to-end customer churn analytics project using **FT-Transformer**, **XGBoost**, and a **Logistic Regression stacking meta-learner**, with a **Streamlit** dashboard.

> **Project scope:** This is a PPT-aligned educational implementation of the proposed workflow. It is not a claim of exact reproduction of every setting or result in the referenced research paper. See [`reports/ASSUMPTIONS_AND_PAPER_ALIGNMENT.md`](reports/ASSUMPTIONS_AND_PAPER_ALIGNMENT.md).

## Highlights

- Customer churn data loading, validation, cleaning, and preprocessing.
- Exploratory Data Analysis (EDA) for churn distribution and customer patterns.
- FT-Transformer-style tabular deep-learning model.
- XGBoost gradient-boosted tree classifier.
- Leakage-aware stacking using out-of-fold (OOF) predictions and Logistic Regression.
- Evaluation with Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, and confusion matrices.
- Streamlit dashboard for model comparison, churn analytics, and CSV-based predictions.

## Workflow

```text
Customer CSV
    ↓
Data validation and preprocessing
    ↓
Exploratory Data Analysis
    ↓
 ┌─────────────────────┬─────────────────────┐
 │    FT-Transformer   │       XGBoost        │
 └─────────────────────┴─────────────────────┘
    ↓                         ↓
      Out-of-fold predictions
                 ↓
    Logistic Regression meta-learner
                 ↓
       Final churn probability
                 ↓
    Evaluation and business dashboard
```

## Tech stack

- **Language:** Python 3.11
- **Data:** Pandas, NumPy
- **Machine learning:** Scikit-learn, XGBoost
- **Deep learning:** PyTorch
- **Dashboard:** Streamlit
- **Visualization:** Matplotlib, Seaborn

## Dataset

The project supports the IBM Telco Customer Churn sample dataset (7,043 customer records).

- [IBM Telco Customer Churn dataset (CSV)](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- [IBM source repository](https://github.com/IBM/telco-customer-churn-on-icp4d)

Download the CSV and save it as:

```text
data/raw/Telco-Customer-Churn.csv
```

Review the source repository's terms before redistributing the dataset. **Do not upload private or personally identifiable customer data to this public repository.**

## Installation (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

## Run the pipeline

```bash
python run_pipeline.py --download-data
```

For a faster development/smoke-test run:

```bash
python run_pipeline.py --fast
```

For a custom CSV:

```bash
python run_pipeline.py --input path/to/customer_data.csv --target Churn
```

The target column must be binary. The default target is `Churn`; supported labels include `Yes/No`, `1/0`, and `True/False`. Some datasets may require schema-specific cleaning.

## Launch the dashboard

After successfully running the pipeline:

```bash
streamlit run app.py
```

The dashboard uses the generated files in `results/` and the saved model bundle in `models/`. These files are created locally when the pipeline runs and are intentionally excluded from this Git repository.

## Repository structure

```text
.
├── app.py
├── run_pipeline.py
├── requirements.txt
├── src/
│   ├── data_utils.py
│   ├── ft_transformer.py
│   └── pipeline.py
├── data/
│   └── README.md
├── models/          # generated model files are ignored by Git
├── results/         # generated metrics and plots are ignored by Git
└── reports/
    ├── ASSUMPTIONS_AND_PAPER_ALIGNMENT.md
    ├── PRESENTATION_SUMMARY.md
    ├── REPORT_OUTLINE.md
    ├── RESULTS_SUMMARY.md
    └── 7_DAY_PLAN.md
```

## Important notes

- The pipeline may generate synthetic data as a fallback when the public dataset cannot be downloaded. Synthetic data is only for software testing; **do not report its metrics as research results**.
- Report only results from a clearly identified dataset and evaluation split.
- The test set should be reserved for final evaluation, not model or threshold tuning.
- A stacking ensemble is not guaranteed to outperform its base models; compare all models fairly.
- Model predictions are estimates, not guaranteed future outcomes or proof of causation.

## Further documentation

- [Assumptions and paper alignment](reports/ASSUMPTIONS_AND_PAPER_ALIGNMENT.md)
- [Report outline](reports/REPORT_OUTLINE.md)
- [Presentation summary](reports/PRESENTATION_SUMMARY.md)
- [Seven-day implementation plan](reports/7_DAY_PLAN.md)

## Author

**S. Logesh**  
Final-year Computer Science and Engineering student

## License

This repository's original source code is provided under the MIT License. Dataset rights and terms remain with their respective owners.
