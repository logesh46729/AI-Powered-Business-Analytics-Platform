# AI-Powered Business Analytics Platform for Bank Customer Churn Prediction

An AI-powered business analytics platform that predicts customer churn using structured banking data and presents prediction results through an interactive Streamlit dashboard.

The platform combines traditional machine learning and deep learning models to estimate customer churn risk and support data-driven customer-retention decisions.

## Project Overview

Customer churn is a major challenge for banks because losing existing customers can affect revenue, customer relationships, and long-term business growth. This project uses machine learning and deep learning techniques to identify customers who may be likely to leave a bank.

The system processes banking customer data, generates churn predictions using multiple models, combines model outputs through an ensemble approach, and displays the results in an interactive dashboard.

## Key Features

- **Banking data analysis:** Accepts customer records from the banking dataset.
- **Data preprocessing:** Prepares input data for model inference using the project's preprocessing workflow.
- **Multiple predictive models:** Uses FT-Transformer, XGBoost, and Logistic Regression.
- **Ensemble prediction:** Combines model probability outputs to produce an overall churn-risk estimate.
- **Risk categorization:** Converts the predicted probability into a customer risk category according to the configured threshold/rules.
- **Interactive dashboard:** Presents customer-level predictions and analytical insights through Streamlit.
- **Batch prediction:** Supports prediction on uploaded CSV data.
- **Export support:** Provides downloadable prediction results and report outputs where implemented in the application.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Dashboard | Streamlit |
| Machine learning | XGBoost, Logistic Regression |
| Deep learning | FT-Transformer |
| Data processing | Pandas, NumPy |
| Model evaluation | Scikit-learn |
| Visualization | Plotly / Matplotlib (as used in the application) |

## System Workflow

1. **Data input:** Provide customer details manually or upload a banking customer CSV file.
2. **Preprocessing:** Validate and transform the input using the preprocessing configuration saved with the trained models.
3. **Model inference:** Generate churn probabilities using FT-Transformer, XGBoost, and Logistic Regression.
4. **Ensemble stage:** Combine the individual model outputs using the configured ensemble method.
5. **Risk assessment:** Assign a churn-risk category based on the configured decision threshold.
6. **Dashboard presentation:** Display prediction results and business-oriented analytical insights.
7. **Export:** Download supported prediction results or reports.

## Project Structure

The following is the intended high-level structure. Refer to the repository for the exact files and folders available in the current version.

```text
AI-Powered-Business-Analytics-Platform/
│
├── app.py                  # Streamlit dashboard
├── run_pipeline.py         # Model training / pipeline entry point
├── requirements.txt        # Python dependencies
│
├── src/
│   ├── data_utils.py       # Data loading and preprocessing utilities
│   ├── ft_transformer.py   # FT-Transformer implementation
│   └── pipeline.py         # Model pipeline and orchestration
│
├── data/                   # Banking dataset and related data files
├── models/                 # Trained models and preprocessing artifacts
├── results/                # Evaluation and prediction outputs
├── reports/                # Generated reports
│
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/logesh46729/AI-Powered-Business-Analytics-Platform.git
cd AI-Powered-Business-Analytics-Platform
```

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal (usually `http://localhost:8501`).

### 5. Run the training pipeline

If you want to train or regenerate the model artifacts, run:

```bash
python run_pipeline.py
```

Run this step only when the required dataset and configuration files are available. If the repository already contains the trained model artifacts required by the dashboard, you may be able to launch the application directly.

## Dataset

This project uses **banking customer data** for customer churn prediction. The dataset contains structured customer information used to identify patterns associated with customers leaving a bank.

Place the dataset in the expected project data directory and use the filename and column format required by the pipeline.

> Note: This repository's dataset is banking-related. It should not be described as the IBM Telco Customer Churn dataset unless that dataset is actually added to and used by the project.

## Models Used

### 1. FT-Transformer
A transformer-based architecture designed for tabular data. It learns relationships between structured customer features to estimate churn probability.

### 2. XGBoost
A gradient-boosting algorithm that builds an ensemble of decision trees. It is used to model nonlinear relationships in customer data.

### 3. Logistic Regression
A traditional classification algorithm used as an additional predictive model and comparison point.

### 4. Ensemble Prediction
The platform combines the probability outputs from the individual models using the ensemble method implemented in the project. The final churn probability is used for risk categorization.

## Evaluation

Model performance should be reported using the metrics generated by the current experiment, such as:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

Add the final measured values from your latest reproducible evaluation here. Do not use estimated or placeholder scores as actual results.

## Application

The Streamlit application is designed to support:

- Individual customer churn prediction.
- CSV-based batch prediction.
- Customer churn-risk identification.
- Presentation of model outputs and analytical insights.
- Downloading supported prediction results and reports.

## Use Cases

- Identifying customers who may be at risk of leaving a bank.
- Supporting customer-retention planning.
- Understanding patterns associated with customer churn.
- Helping banking teams prioritize customer-retention efforts.

## Future Enhancements

- Explainable AI using SHAP or other feature-importance methods.
- Model monitoring and data-drift detection.
- Integration with live banking data sources.
- Additional business KPIs and customer-segmentation insights.

## Disclaimer

This project is developed for academic and educational purposes. Predictions are model estimates and should not be treated as guaranteed customer behavior or used as the sole basis for real banking decisions.

## Author

**S. Logesh**

GitHub: [@logesh46729](https://github.com/logesh46729)

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.
