# Dataset instructions

The pipeline downloads the IBM Telco Customer Churn sample CSV to `data/raw/Telco-Customer-Churn.csv` on first run.

Source URL: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
Repository: https://github.com/IBM/telco-customer-churn-on-icp4d

Manual download (PowerShell):

```powershell
New-Item -ItemType Directory -Force data/raw
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" -OutFile "data/raw/Telco-Customer-Churn.csv"
```

The data is not bundled in this ZIP. If the download fails, the pipeline generates synthetic demo data so the software can be smoke-tested. Clearly identify which source was used in any report.
