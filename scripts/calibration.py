"""Probability calibration for the LightGBM fraud model.

Question: the amount-aware rule (flag if p x amount >= review cost) needs
probabilities that mean what they say. Part 1 found that this rule lost to the
default 0.5 threshold at review cost 5 and suggested miscalibration in the
middle of the score range as one possible reason. This script tests that.

Run from the repository root:  python scripts/calibration.py
Writes results/calibration_metrics.json and reports/figures/calibration_reliability.png.

Design
- Same data, deduplication, 60/20/20 split, features and LightGBM settings as
  notebooks/fraud_detection.ipynb (seed 42), so the uncalibrated scores match Part 1.
- Two calibrators, each fitted on data the test set never touches:
  A. fitted on the validation set (about 95 frauds);
  B. cross-fitted: 5-fold out-of-fold LightGBM scores on train + validation
     (about 380 frauds), number of trees fixed to Part 1's early-stopping value.
- Methods: Platt scaling (logistic regression on the log-odds of the score,
  2 parameters) and isotonic regression (monotone step function).
- Test-set metrics: Brier score, log loss, expected calibration error (ECE),
  observed fraud rate vs mean predicted probability by score band, PR-AUC
  (to confirm calibration does not change ranking much), and the cost of the
  amount-aware rule at several review costs, with paired bootstrap CIs.
- Larger-sample check: the test set holds only 94 frauds, so the same policy
  comparison is repeated on the out-of-fold scores of train + validation
  (220,530 transactions, 379 frauds). Caveat: the number of trees was chosen
  by early stopping on the validation set, which is part of this sample.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore", message=".*'eval_set' is deprecated.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from fraud_utils import alert_costs, load_data  # noqa: E402

SEED = 42
EPS = 1e-6
FEATURES = [f"V{i}" for i in range(1, 29)] + ["log_amount"]
GBM_PARAMS = dict(learning_rate=0.02, num_leaves=15, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1)
REVIEW_COSTS = [1, 2, 5, 10, 25, 50]


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Platt:
    def fit(self, s, y):
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(s).reshape(-1, 1), y)
        return self

    def predict(self, s):
        return self.m.predict_proba(logit(s).reshape(-1, 1))[:, 1]


class Isotonic:
    def fit(self, s, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
        return self

    def predict(self, s):
        return self.m.predict(s)


def ece(y, p, bins=(0, 1e-3, 1e-2, 0.1, 0.5, 0.9, 1.0)):
    """Expected calibration error over fixed score bands (weighted by band size)."""
    y, p = np.asarray(y), np.asarray(p)
    idx = np.digitize(p, bins[1:-1], right=True)
    total = 0.0
    for b in np.unique(idx):
        m = idx == b
        total += m.sum() * abs(p[m].mean() - y[m].mean())
    return total / len(y)


def band_table(y, p, bins=(0, 1e-3, 1e-2, 0.1, 0.5, 0.9, 1.0)):
    cut = pd.cut(p, bins, include_lowest=True)
    return (pd.DataFrame({"p": p, "y": np.asarray(y)}).groupby(cut, observed=True)
            .agg(n=("y", "size"), frauds=("y", "sum"), mean_p=("p", "mean"), fraud_rate=("y", "mean")))


def cost_diff_ci(y, amount, flags, ref, rc, n_boot=1000, seed=SEED):
    y = np.asarray(y).astype(bool)
    per = lambda f: rc * f + amount * (y & ~f)
    d = per(flags) - per(ref)
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(d.sum()), float(lo), float(hi)


def cost_ratio_ci(y, amount, flags, ref, rc, n_boot=2000, seed=SEED):
    """Percentile bootstrap CI for the relative change cost(flags) / cost(ref) - 1.

    Numerator and denominator are recomputed on every resample, so the interval
    reflects that both costs move together when a large fraud is drawn or left out.
    """
    y = np.asarray(y).astype(bool)
    per = lambda f: rc * f + amount * (y & ~f)
    a, b = per(flags), per(ref)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        k = rng.integers(0, len(a), len(a))
        boots.append(a[k].sum() / b[k].sum() - 1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(a.sum() / b.sum() - 1), float(lo), float(hi)


def main():
    df = load_data(str(ROOT / "data")).drop_duplicates().reset_index(drop=True)
    df["log_amount"] = np.log1p(df["Amount"])
    train, temp = train_test_split(df, test_size=0.4, stratify=df["Class"], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp["Class"], random_state=SEED)
    Xtr, ytr = train[FEATURES], train["Class"].values
    Xva, yva = val[FEATURES], val["Class"].values
    Xte, yte = test[FEATURES], test["Class"].values
    amt_te = test["Amount"].values

    gbm = lgb.LGBMClassifier(n_estimators=3000, **GBM_PARAMS)
    gbm.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
            callbacks=[lgb.early_stopping(100, verbose=False)])
    n_trees = int(gbm.best_iteration_)
    s_va = gbm.predict_proba(Xva)[:, 1]
    s_te = gbm.predict_proba(Xte)[:, 1]
    check = {"trees": n_trees, "test_pr_auc": average_precision_score(yte, s_te),
             "default_0.5_cost_rc5": alert_costs(yte, amt_te, s_te >= 0.5, 5)["total_cost"]}
    print("reproduction check:", check)

    # Cross-fitted out-of-fold scores on train + validation.
    trval = pd.concat([train, val])
    X_all, y_all = trval[FEATURES], trval["Class"].values
    oof = np.zeros(len(trval))
    for tr_i, ho_i in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_all, y_all):
        m = lgb.LGBMClassifier(n_estimators=n_trees, **GBM_PARAMS).fit(X_all.iloc[tr_i], y_all[tr_i])
        oof[ho_i] = m.predict_proba(X_all.iloc[ho_i])[:, 1]

    variants = {"Uncalibrated": s_te}
    for src_name, (s_fit, y_fit) in {"val": (s_va, yva), "crossfit": (oof, y_all)}.items():
        for cname, C in {"Platt": Platt, "Isotonic": Isotonic}.items():
            variants[f"{cname} ({src_name})"] = C().fit(s_fit, y_fit).predict(s_te)

    default_flags = s_te >= 0.5
    rows, bands, costs = {}, {}, {}
    for name, p in variants.items():
        rows[name] = {
            "brier": brier_score_loss(yte, p),
            "log_loss": log_loss(yte, np.clip(p, EPS, 1 - EPS)),
            "ece": ece(yte, p),
            "mean_p": float(p.mean()), "fraud_rate": float(yte.mean()),
            "pr_auc": average_precision_score(yte, p),
        }
        bands[name] = band_table(yte, p)
        c = {}
        for rc in REVIEW_COSTS:
            flags = p * amt_te >= rc
            r = alert_costs(yte, amt_te, flags, rc)
            d, lo, hi = cost_diff_ci(yte, amt_te, flags, default_flags, rc)
            c[rc] = {"alerts": r["alerts"], "caught": r["frauds_caught"], "cost": r["total_cost"],
                     "vs_default": d, "ci": [lo, hi],
                     "default_cost": alert_costs(yte, amt_te, default_flags, rc)["total_cost"]}
        costs[name] = c

    metrics = pd.DataFrame(rows).T
    print(metrics.round(5).to_string())
    for name in variants:
        print(f"\n{name}\n", bands[name].round(4).to_string())
    print("\nAmount-aware rule cost by review cost (vs default 0.5 threshold, paired bootstrap 95% CI)")
    for name in variants:
        print(name, {rc: (round(v["cost"]), round(v["vs_default"]), [round(x) for x in v["ci"]])
                     for rc, v in costs[name].items()})

    # Larger-sample check: default 0.5 vs amount-aware rule on out-of-fold scores (raw, no calibrator).
    amt_all = trval["Amount"].values
    oof_costs = {}
    for rc in REVIEW_COSTS:
        d_flags, a_flags = oof >= 0.5, oof * amt_all >= rc
        r_d, r_a = alert_costs(y_all, amt_all, d_flags, rc), alert_costs(y_all, amt_all, a_flags, rc)
        d, lo, hi = cost_diff_ci(y_all, amt_all, a_flags, d_flags, rc)
        pct, plo, phi = cost_ratio_ci(y_all, amt_all, a_flags, d_flags, rc)
        oof_costs[rc] = {"default": r_d, "amount_aware": r_a, "diff": d, "ci": [lo, hi],
                         "pct_change": pct, "pct_change_ci": [plo, phi]}
        print(f"OOF rc={rc}: default {r_d['total_cost']:,.0f} ({r_d['alerts']} alerts), amount-aware "
              f"{r_a['total_cost']:,.0f} ({r_a['alerts']} alerts), diff {d:+,.0f} [{lo:+,.0f}, {hi:+,.0f}], "
              f"{pct:+.1%} [{plo:+.1%}, {phi:+.1%}]")

    # Why the amount-aware rule lost on test at review cost 5.
    only_a = (s_te * amt_te >= 5) & ~default_flags
    only_d = default_flags & ~(s_te * amt_te >= 5)
    test_gap = {"extra_alerts": int(only_a.sum()), "extra_alerts_frauds": int(yte[only_a].sum()),
                "extra_alerts_expected_frauds": float(s_te[only_a].sum()),
                "extra_alerts_expected_fraud_value": float((s_te[only_a] * amt_te[only_a]).sum()),
                "dropped_alerts": int(only_d.sum()), "dropped_frauds": int(yte[only_d].sum()),
                "dropped_frauds_value": float(amt_te[only_d & (yte == 1)].sum())}
    print("test gap at review cost 5:", test_gap)

    # Reliability plot (test set).
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name in ["Uncalibrated", "Platt (crossfit)", "Isotonic (crossfit)"]:
        b = bands[name]
        ax.plot(b["mean_p"].clip(1e-5), b["fraud_rate"].clip(1e-5), marker="o", label=name)
    ax.plot([1e-5, 1], [1e-5, 1], ls="--", color="grey", label="perfect calibration")
    ax.set(xscale="log", yscale="log", xlabel="mean predicted probability (score band)",
           ylabel="observed fraud rate", title="Reliability on the test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    (ROOT / "reports/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "reports/figures/calibration_reliability.png", dpi=110)

    out = {"reproduction_check": check, "test_metrics": metrics.round(6).to_dict(orient="index"),
           "score_bands": {k: [dict(band=str(ix), **{c: float(v.loc[ix, c]) for c in v.columns})
                               for ix in v.index] for k, v in bands.items()},
           "amount_aware_rule_costs": costs,
           "oof_check": {"rows": int(len(y_all)), "frauds": int(y_all.sum()), "by_review_cost": oof_costs},
           "test_gap_review_cost_5": test_gap}
    (ROOT / "results/calibration_metrics.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
