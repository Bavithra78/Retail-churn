"""Train churn classifiers with a leakage-safe time split.

Features use data before a cutoff date; the label looks at the window after
it. Model choice uses cross-validation on the training customers only.
"""
import json

import joblib
import matplotlib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config
from src.features import churn_label, customer_features, load_clean

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np  # noqa: E402


def candidates():
    seed = config.RANDOM_STATE
    logreg = Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000,
                                     class_weight="balanced")),
    ])
    forest = Pipeline([
        ("model", RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=seed, n_jobs=-1)),
    ])
    return {
        "logistic_regression": (logreg, {"model__C": [0.01, 0.1, 1, 10]}),
        "random_forest": (forest, {
            "model__max_depth": [4, 6, 8],
            "model__min_samples_leaf": [5, 15, 30]}),
    }


def dataset_at(df, cutoff, window):
    x = customer_features(df, cutoff).clip(lower=0)
    return x, churn_label(df, x.index, cutoff, window)


def main():
    df = load_clean()
    end = df["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    window = config.CHURN_WINDOW_DAYS
    cutoff = end - pd.Timedelta(days=window)
    x, y = dataset_at(df, cutoff, window)
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE)

    cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
    fitted, results = {}, {}
    for name, (pipe, grid) in candidates().items():
        search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc")
        search.fit(x_tr, y_tr)
        pred = search.predict(x_te)
        prob = search.predict_proba(x_te)[:, 1]
        fitted[name] = search.best_estimator_
        results[name] = {
            "cv_roc_auc": search.best_score_,
            "test_roc_auc": roc_auc_score(y_te, prob),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "best_params": search.best_params_,
        }
    best = max(results, key=lambda n: results[n]["cv_roc_auc"])
    model = fitted[best]

    # Out-of-time check: train on an earlier period, score the later one.
    early = cutoff - pd.Timedelta(days=window)
    x_old, y_old = dataset_at(df, early, window)
    old_model = candidates()[best][0]
    old_model.set_params(**results[best]["best_params"])
    old_model.fit(x_old, y_old)
    oot_auc = roc_auc_score(y, old_model.predict_proba(x)[:, 1])

    report = {
        "churn_window_days": window, "cutoff": str(cutoff.date()),
        "customers": len(x), "churn_rate": float(y.mean()),
        "selected_model": best, "out_of_time_roc_auc": oot_auc,
        "models": results,
    }
    (config.REPORTS / "metrics.json").write_text(
        json.dumps(report, indent=2))
    joblib.dump(model, config.MODELS / "churn_model.joblib")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, est in fitted.items():
        RocCurveDisplay.from_estimator(est, x_te, y_te, ax=axes[0], name=name)
    ConfusionMatrixDisplay.from_estimator(
        model, x_te, y_te, ax=axes[1], display_labels=["Active", "Churn"])
    fig.tight_layout()
    fig.savefig(config.FIGURES / "model_evaluation.png", dpi=150)
    plt.close(fig)

    estimator = model[-1]
    weights = (estimator.feature_importances_
               if hasattr(estimator, "feature_importances_")
               else np.abs(estimator.coef_[0]))
    imp = pd.Series(weights, index=x.columns).sort_values()
    ax = imp.plot.barh(figsize=(7, 5), title=f"Feature weight: {best}")
    ax.figure.tight_layout()
    ax.figure.savefig(config.FIGURES / "feature_importance.png", dpi=150)
    plt.close(ax.figure)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
