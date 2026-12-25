"""Download, load into PostgreSQL and clean the transaction data."""
import urllib.request

import pandas as pd
from sqlalchemy import create_engine, text

from src import config


def download_raw():
    """Fetch the raw CSV once; the file is never modified afterwards."""
    if not config.RAW_CSV.exists():
        config.RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(config.DATA_URL, config.RAW_CSV)


def load_to_postgres(engine):
    """Load the raw CSV into the raw_transactions table."""
    raw = pd.read_csv(
        config.RAW_CSV,
        encoding="latin-1",
        dtype={"InvoiceNo": str, "StockCode": str},
    )
    raw.columns = [
        "invoice_no", "stock_code", "description", "quantity",
        "invoice_date", "unit_price", "customer_id", "country",
    ]
    raw["invoice_date"] = pd.to_datetime(
        raw["invoice_date"], format="%m/%d/%Y %H:%M"
    )
    raw["customer_id"] = raw["customer_id"].astype("Int64")
    raw.to_sql(
        "raw_transactions", engine, if_exists="replace",
        index=False, chunksize=10000, method="multi",
    )


def clean(df):
    """Remove exact duplicates and flag (not drop) unusual rows.

    About a quarter of rows have no customer_id. Dropping them would break
    the 5% data-loss limit, so they stay in the data for sales analysis and
    are left out only of customer-level modelling.
    """
    start_rows = len(df)
    df = df.drop_duplicates().copy()
    df["description"] = df["description"].fillna("UNKNOWN").str.strip()
    df["is_guest"] = df["customer_id"].isna()
    df["is_cancelled"] = df["invoice_no"].str.startswith("C")
    df["is_valid_sale"] = (
        ~df["is_cancelled"] & (df["quantity"] > 0) & (df["unit_price"] > 0)
    )
    df["line_total"] = df["quantity"] * df["unit_price"]
    # Cap extreme values in separate columns; originals are preserved.
    for col in ["quantity", "unit_price"]:
        upper = df.loc[df["is_valid_sale"], col].quantile(0.999)
        df[f"{col}_capped"] = df[col].clip(lower=-upper, upper=upper)
    df["line_total_capped"] = (
        df["quantity_capped"] * df["unit_price_capped"]
    )
    dropped_pct = 100 * (start_rows - len(df)) / start_rows
    assert dropped_pct <= 5, f"Dropped {dropped_pct:.2f}% of rows"
    return df, dropped_pct


def main():
    download_raw()
    engine = create_engine(config.DATABASE_URL)
    load_to_postgres(engine)
    with engine.connect() as conn:
        raw = pd.read_sql(
            text("SELECT * FROM raw_transactions"), conn,
            parse_dates=["invoice_date"],
        )
    df, dropped_pct = clean(raw)
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.INTERIM / "transactions_clean.csv", index=False)
    print(f"Raw rows {len(raw):,} | clean rows {len(df):,} "
          f"| dropped {dropped_pct:.2f}%")


if __name__ == "__main__":
    main()
