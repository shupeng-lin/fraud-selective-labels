"""Helper functions for the credit card fraud detection notebook.

Kept in a separate module so the notebook stays readable and the cost logic
can be tested on its own (see tests/test_fraud_utils.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import average_precision_score, roc_auc_score

OPENML_ID = 1597  # "creditcard" on OpenML, a mirror of the ULB / Worldline dataset


def load_data(data_home: str = "../data") -> pd.DataFrame:
    """Download (first run only) and return the dataset as a DataFrame.

    Columns: V1..V28 (PCA components), Amount, Class (1 = fraud).
    """
    bunch = fetch_openml(data_id=OPENML_ID, as_frame=True, data_home=data_home, parser="auto")
    df = bunch.frame.copy()
    df["Class"] = df["Class"].astype(int)
    return df


def alert_costs(y_true, amount, y_pred, review_cost: float) -> dict:
    """Total cost of a set of fraud alerts.

    Cost model (an assumption, stated in the README):
      - every alert (predicted fraud) is reviewed by an analyst at `review_cost`;
      - a fraud that is NOT flagged loses its full transaction amount;
      - a fraud that IS flagged is stopped, so only the review cost is paid;
      - a legitimate transaction that is not flagged costs nothing.
    """
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    amount = np.asarray(amount, dtype=float)

    review = review_cost * y_pred.sum()
    missed = amount[y_true & ~y_pred].sum()
    return {
        "alerts": int(y_pred.sum()),
        "frauds_caught": int((y_true & y_pred).sum()),
        "frauds_missed": int((y_true & ~y_pred).sum()),
        "false_alarms": int((~y_true & y_pred).sum()),
        "review_cost": float(review),
        "missed_fraud_loss": float(missed),
        "total_cost": float(review + missed),
    }


def cost_curve(y_true, amount, scores, review_cost: float, thresholds=None) -> pd.DataFrame:
    """Total cost for each candidate threshold (alert when score >= threshold)."""
    scores = np.asarray(scores, dtype=float)
    if thresholds is None:
        # Log-spaced grid: most of the action happens at very small or very large scores.
        thresholds = np.unique(np.concatenate([np.logspace(-4, 0, 400), [0.5]]))
    rows = []
    for t in thresholds:
        r = alert_costs(y_true, amount, scores >= t, review_cost)
        r["threshold"] = float(t)
        rows.append(r)
    return pd.DataFrame(rows)


def best_threshold(y_true, amount, scores, review_cost: float, thresholds=None) -> float:
    """Threshold with the lowest total cost (ties broken by the highest threshold)."""
    curve = cost_curve(y_true, amount, scores, review_cost, thresholds)
    lowest = curve["total_cost"].min()
    return float(curve.loc[curve["total_cost"] == lowest, "threshold"].max())


def bootstrap_ci(y_true, scores, metric=average_precision_score, n_boot: int = 1000,
                 seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap confidence interval for a ranking metric.

    Resamples frauds and non-frauds separately (stratified), so every resample
    keeps the same number of frauds as the test set.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y_true == 1)
    neg = np.flatnonzero(y_true == 0)
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        stats.append(metric(y_true[idx], scores[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(metric(y_true, scores)), float(lo), float(hi)


def paired_bootstrap_ci(y_true, scores_a, scores_b, metric=average_precision_score,
                        n_boot: int = 1000, seed: int = 42,
                        alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and stratified paired bootstrap CI for metric(a) - metric(b)."""
    y_true = np.asarray(y_true)
    scores_a = np.asarray(scores_a)
    scores_b = np.asarray(scores_b)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y_true == 1)
    neg = np.flatnonzero(y_true == 0)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        diffs.append(metric(y_true[idx], scores_a[idx]) - metric(y_true[idx], scores_b[idx]))
    est = float(metric(y_true, scores_a) - metric(y_true, scores_b))
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)


def summarise(name: str, y_true, scores) -> dict:
    """Threshold-free metrics for one model."""
    return {
        "model": name,
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
    }
