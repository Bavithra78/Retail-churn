# Retail Customer Segmentation and Churn Prediction

RFM segmentation and 60-day churn prediction on the UCI Online Retail data.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Create a PostgreSQL database named `retail`, then set the connection string:
```bash
export DATABASE_URL="postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/retail"
# Windows PowerShell: $env:DATABASE_URL="postgresql+psycopg2://..."
```

## Run
```bash
python -m src.dataset           # download, load to PostgreSQL, clean
python -m src.segmentation      # RFM + K-Means
python -m src.modeling.train    # churn models and metrics
python -m src.modeling.predict  # customer scores for the dashboard
```
Then run the notebooks in order (`jupyter notebook`).
`sql/customer_summary.sql` gives the flattened customer view.

## Layout
`data/` raw, interim, processed · `notebooks/` analysis · `src/` code ·
`sql/` queries · `models/` saved models · `reports/` report and figures ·
`dashboard/` BI build guide

## Results
See `reports/final_report.md`. Test ROC-AUC is 0.735 (CV 0.756) against a 0.75 target.

## Data source
Chen, D. (2015). Online Retail. UCI Machine Learning Repository (CC BY 4.0).
