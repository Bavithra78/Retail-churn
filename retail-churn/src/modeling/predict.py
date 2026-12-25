"""Score current customers and export the dashboard tables."""
import joblib
import pandas as pd

from src import config
from src.features import customer_features, load_clean


def main():
    df = load_clean()
    as_of = df["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    x = customer_features(df, as_of).clip(lower=0)
    model = joblib.load(config.MODELS / "churn_model.joblib")

    segments = pd.read_csv(config.PROCESSED / "customer_segments.csv",
                           index_col="customer_id")
    out = x[["recency", "frequency", "monetary"]].copy()
    out["segment"] = segments["segment"]
    out["churn_probability"] = model.predict_proba(x)[:, 1].round(3)
    out["risk_level"] = pd.cut(out["churn_probability"], [-0.01, 0.4, 0.7, 1],
                               labels=["Low", "Medium", "High"])
    out.sort_values(["churn_probability", "monetary"], ascending=False).to_csv(
        config.PROCESSED / "customer_scores.csv")

    sales = df[df["is_valid_sale"]].copy()
    sales["date"] = sales["invoice_date"].dt.date
    daily = sales.groupby(["date", "country"], as_index=False).agg(
        revenue=("line_total", "sum"), orders=("invoice_no", "nunique"))
    daily.to_csv(config.PROCESSED / "daily_sales.csv", index=False)
    print(out["risk_level"].value_counts().to_string())


if __name__ == "__main__":
    main()
