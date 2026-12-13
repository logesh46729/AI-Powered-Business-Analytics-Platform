"""Data acquisition and conservative cleaning for churn classification."""
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DEFAULT_DATA = Path("data/raw/Telco-Customer-Churn.csv")


def make_synthetic_data(n=1200, seed=42):
    """Create demo-only data if public data cannot be downloaded.

    Labels are generated from a simple illustrative rule. Metrics on this data
    are NOT evidence of real-world model performance.
    """
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, n)
    monthly = np.round(rng.normal(70, 25, n).clip(18, 125), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .20])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[.35, .45, .20])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n)
    paperless = rng.choice(["Yes", "No"], n)
    tech_support = rng.choice(["Yes", "No", "No internet service"], n, p=[.3, .5, .2])
    senior = rng.choice([0, 1], n, p=[.84, .16])
    partner = rng.choice(["Yes", "No"], n)
    # Synthetic label rule with noise. It is intentionally only a demo.
    logit = (-1.3 - .035 * tenure + .018 * (monthly - 65)
             + .9 * (contract == "Month-to-month")
             + .35 * (internet == "Fiber optic")
             + .4 * (payment == "Electronic check")
             + .25 * (tech_support == "No") + .2 * senior)
    prob = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, prob)
    return pd.DataFrame({
        "customerID": [f"DEMO{i:05d}" for i in range(n)],
        "tenure": tenure, "MonthlyCharges": monthly,
        "TotalCharges": np.round(tenure * monthly * rng.uniform(.85, 1.15, n), 2),
        "Contract": contract, "InternetService": internet,
        "PaymentMethod": payment, "PaperlessBilling": paperless,
        "TechSupport": tech_support, "SeniorCitizen": senior,
        "Partner": partner, "Churn": np.where(churn == 1, "Yes", "No")
    })


def load_data(path=None, allow_download=True):
    """Load a provided CSV, or download IBM sample to the default path.

    Returns (dataframe, source_label). If network access fails, a synthetic
    dataset is generated so the project remains runnable.
    """
    path = Path(path) if path else DEFAULT_DATA
    if path.exists():
        df = pd.read_csv(path)
        return df, f"CSV: {path}"
    if allow_download and path == DEFAULT_DATA:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            request = urllib.request.Request(DATA_URL, headers={"User-Agent": "AcademicChurnProject/1.0"})
            with urllib.request.urlopen(request, timeout=20) as response:
                path.write_bytes(response.read())
            return pd.read_csv(path), f"IBM public sample downloaded: {path}"
        except Exception as exc:
            print(f"WARNING: Could not download public dataset ({exc}). Using synthetic demo data.")
    return make_synthetic_data(), "SYNTHETIC DEMO DATA — not for reporting research results"


def clean_data(df, target="Churn"):
    """Clean common IBM Telco quirks without fitting anything on held-out rows."""
    df = df.copy()
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Columns: {list(df.columns)}")
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
    # Target normalization supports common binary labels.
    if df[target].dtype == object:
        mapping = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0, "churn": 1, "not churn": 0}
        normalized = df[target].astype(str).str.strip().str.lower()
        mapped = normalized.map(mapping)
        if mapped.isna().any():
            values = sorted(normalized.unique().tolist())
            raise ValueError(f"Unsupported target labels in '{target}': {values}. Use Yes/No or 1/0.")
        df[target] = mapped.astype(int)
    else:
        unique = set(pd.Series(df[target]).dropna().unique().tolist())
        if not unique.issubset({0, 1}):
            raise ValueError(f"Target '{target}' must be binary (0/1 or Yes/No); found {unique}")
        df[target] = df[target].astype(int)
    df = df.dropna(subset=[target]).drop_duplicates()
    return df
