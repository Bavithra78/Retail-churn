"""Customer-level RFM and behaviour features."""
import pandas as pd

from src import config


def load_clean():
    return pd.read_csv(
        config.INTERIM / "transactions_clean.csv",
        parse_dates=["invoice_date"],
        dtype={"invoice_no": str, "stock_code": str},
    )


def customer_features(df, as_of):
    """Features from transactions strictly before ``as_of`` (no leakage)."""
    past = df[(df["invoice_date"] < as_of) & ~df["is_guest"]]
    sales = past[past["is_valid_sale"]]
    feats = sales.groupby("customer_id").agg(
        first=("invoice_date", "min"),
        last=("invoice_date", "max"),
        frequency=("invoice_no", "nunique"),
        monetary=("line_total_capped", "sum"),
        items=("quantity_capped", "sum"),
        products=("stock_code", "nunique"),
        active_months=("invoice_date",
                       lambda s: s.dt.to_period("M").nunique()),
    )
    feats["recency"] = (as_of - feats["last"]).dt.days
    feats["tenure"] = (as_of - feats["first"]).dt.days
    feats["avg_order_value"] = feats["monetary"] / feats["frequency"]
    feats["avg_gap"] = (
        (feats["last"] - feats["first"]).dt.days
        / (feats["frequency"] - 1).clip(lower=1)
    )
    for days in (30, 90):
        start = as_of - pd.Timedelta(days=days)
        recent = sales[sales["invoice_date"] >= start]
        feats[f"orders_{days}d"] = recent.groupby("customer_id")[
            "invoice_no"].nunique()
        feats[f"spend_{days}d"] = recent.groupby("customer_id")[
            "line_total_capped"].sum()
    cancels = past[past["is_cancelled"]].groupby("customer_id")[
        "invoice_no"].nunique()
    feats["cancellations"] = cancels
    return feats.drop(columns=["first", "last"]).fillna(0)


def churn_label(df, customers, as_of, window=config.CHURN_WINDOW_DAYS):
    """1 if the customer makes no purchase in the window after ``as_of``."""
    end = as_of + pd.Timedelta(days=window)
    future = df[(df["invoice_date"] >= as_of) & (df["invoice_date"] < end)
                & df["is_valid_sale"] & ~df["is_guest"]]
    active = set(future["customer_id"])
    return pd.Series([int(c not in active) for c in customers],
                     index=customers, name="churn")
