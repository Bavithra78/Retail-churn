"""Project paths and constants."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "online_retail.csv"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

DATA_URL = (
    "https://raw.githubusercontent.com/databricks/"
    "Spark-The-Definitive-Guide/master/data/retail-data/all/"
    "online-retail-dataset.csv"
)
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/retail",
)

CHURN_WINDOW_DAYS = 60
RANDOM_STATE = 42
