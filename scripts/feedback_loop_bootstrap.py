"""Paired bootstrap CIs for the approved-only retraining deltas (approved-only minus full-data model).

Run from the project root (downloads the data from OpenML on first run):
    python scripts/feedback_loop_bootstrap.py
Writes results/feedback_loop_bootstrap.json.
Out-of-fold scores of both models are held fixed; only the evaluation rows are
resampled (frauds and non-frauds separately), so retraining noise is not included.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import selective_labels as sl  # noqa: E402

N_BOOT = 300
REVIEW_COST = 5
NAMES = ["oof_pr_auc", "recall_top_0_15pct", "false_alarms_p_ge_0_5", "total_cost_p_ge_0_5"]


def deltas(idx, y, amt, full, app):
    """PR-AUC, recall@top 0.15%, false alarms@p>=0.5, total cost@p>=0.5 (review cost 5)."""
    yy, a = y[idx], amt[idx]
    out = []
    for s in (full, app):
        ss = s[idx]
        top = np.zeros(len(idx), bool)
        top[np.argsort(-ss, kind="stable")[: int(round(len(idx) * 0.0015))]] = True
        flag = ss >= 0.5
        out.append((average_precision_score(yy, ss), (yy & top).sum() / yy.sum(),
                    (~yy & flag).sum(), REVIEW_COST * flag.sum() + a[yy & ~flag].sum()))
    return np.array(out[1]) - np.array(out[0])


def main():
    df = sl.load_deduped_dataset(ROOT / "data")
    y = df["Class"].to_numpy(bool)
    amt = df["Amount"].to_numpy(float)
    splits = sl.build_shared_cv_splits(y.astype(int), 5, 42)
    leg = sl.fit_oof_legacy_scores(df, splits, 3)
    full = sl.fit_oof_challenger_scores(df, splits, 42)
    app = sl.evaluate_feedback_loop(df, splits, leg, full, 3, 0.01, 0.01, 42)["approved_only_scores"]

    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    boot = np.array([deltas(np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)]),
                            y, amt, full, app)
                     for _ in range(N_BOOT)])
    point = deltas(np.arange(len(y)), y, amt, full, app)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    for n, p, l, h in zip(NAMES, point, lo, hi):
        print(f"{n:>22}: {p:+.4f}  95% CI [{l:+.4f}, {h:+.4f}]")

    out = {"description": "approved-only minus full-data model; paired bootstrap over evaluation rows "
                          "(frauds and non-frauds resampled separately), model scores held fixed",
           "n_boot": N_BOOT, "review_cost": REVIEW_COST,
           "delta": {n: {"point": float(p), "ci_95": [float(l), float(h)]}
                     for n, p, l, h in zip(NAMES, point, lo, hi)}}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/feedback_loop_bootstrap.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
