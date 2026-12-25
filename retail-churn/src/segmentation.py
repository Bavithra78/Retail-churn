"""RFM segmentation with K-Means."""
import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config
from src.features import customer_features, load_clean

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RFM = ["recency", "frequency", "monetary"]
N_CLUSTERS = 4


def build_pipeline(k):
    return Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
        ("kmeans", KMeans(k, n_init=20, random_state=config.RANDOM_STATE)),
    ])


def evaluate_k(rfm):
    """Inertia and silhouette for k = 2..8."""
    rows = []
    for k in range(2, 9):
        pipe = build_pipeline(k)
        labels = pipe.fit_predict(rfm)
        scaled = pipe[:-1].transform(rfm)
        rows.append({"k": k, "inertia": pipe[-1].inertia_,
                     "silhouette": silhouette_score(scaled, labels)})
    return pd.DataFrame(rows)


def name_segments(profile):
    """Rank clusters by a combined RFM score and give business names."""
    score = (profile["frequency"].rank() + profile["monetary"].rank()
             - profile["recency"].rank())
    order = score.sort_values(ascending=False).index
    middle = list(order[1:3])
    # Of the two middle clusters, the more recent one is the newer group.
    recent, stale = profile.loc[middle, "recency"].sort_values().index
    return {order[0]: "Champions", recent: "Recent / Promising",
            stale: "At Risk", order[3]: "Lost / Hibernating"}


def main():
    df = load_clean()
    as_of = df["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    customers = customer_features(df, as_of)
    rfm = customers[RFM].clip(lower=0)

    scores = evaluate_k(rfm)
    scores.to_csv(config.REPORTS / "cluster_selection.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in zip(axes, ["inertia", "silhouette"],
                              ["Elbow method", "Silhouette score"]):
        ax.plot(scores["k"], scores[col], marker="o")
        ax.set(title=title, xlabel="k")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "cluster_selection.png", dpi=150)
    plt.close(fig)

    pipe = build_pipeline(N_CLUSTERS)
    customers["cluster"] = pipe.fit_predict(rfm)
    profile = customers.groupby("cluster")[RFM].median()
    customers["segment"] = customers["cluster"].map(name_segments(profile))
    joblib.dump(pipe, config.MODELS / "kmeans_rfm.joblib")
    customers.to_csv(config.PROCESSED / "customer_segments.csv")

    summary = customers.groupby("segment").agg(
        customers=("recency", "size"), recency=("recency", "median"),
        frequency=("frequency", "median"),
        monetary=("monetary", "median"), revenue=("monetary", "sum"),
    )
    summary["revenue_share_pct"] = (
        100 * summary["revenue"] / summary["revenue"].sum())
    summary.round(1).to_csv(config.REPORTS / "segment_summary.csv")
    print(scores.round(3).to_string(index=False))
    print(summary.round(1).to_string())


if __name__ == "__main__":
    main()
