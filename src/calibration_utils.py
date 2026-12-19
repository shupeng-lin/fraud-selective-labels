"""Calibrators, calibration metrics, cost bootstrap helpers and the reliability figure
used by scripts/calibration.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

SEED = 42
EPS = 1e-6
BANDS = (0, 1e-3, 1e-2, 0.1, 0.5, 0.9, 1.0)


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


def ece(y, p, bins=BANDS):
    """Expected calibration error over fixed score bands (weighted by band size)."""
    y, p = np.asarray(y), np.asarray(p)
    idx = np.digitize(p, bins[1:-1], right=True)
    total = 0.0
    for b in np.unique(idx):
        m = idx == b
        total += m.sum() * abs(p[m].mean() - y[m].mean())
    return total / len(y)


def band_table(y, p, bins=BANDS):
    cut = pd.cut(p, bins, include_lowest=True)
    return (pd.DataFrame({"p": p, "y": np.asarray(y)}).groupby(cut, observed=True)
            .agg(n=("y", "size"), frauds=("y", "sum"), mean_p=("p", "mean"), fraud_rate=("y", "mean")))


def cost_diff_ci(y, amount, flags, ref, rc, n_boot=1000, seed=SEED):
    """Paired bootstrap CI for cost(flags) - cost(ref); returns (point, lo, hi)."""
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


def plot_calibration(bands: dict, oof_by_rc: dict, out_path: str | Path) -> Path:
    """Two panels: (A) test-set reliability by score band, (B) out-of-fold relative cost change
    of the amount-aware rule against the default 0.5 threshold, with bootstrap 95% CIs.

    bands: name -> band_table() output; must include "Uncalibrated".
    oof_by_rc: review cost -> dict with "pct_change" and "pct_change_ci".
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    colours = {"Uncalibrated": "#222222", "Platt (crossfit)": "#348ABD", "Isotonic (crossfit)": "#2E8B57"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=130)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)

    lim = (1e-5, 1.5)
    ax1.plot(lim, lim, ls="--", color="#777777", lw=1, label="Perfect calibration")
    for name, colour in colours.items():
        if name not in bands:
            continue
        b = bands[name]
        ax1.plot(b["mean_p"].clip(1e-5), b["fraud_rate"].clip(1e-5), marker="o", ms=5, lw=1.6,
                 color=colour, label=name.replace("crossfit", "out-of-fold fit"))
    raw = bands["Uncalibrated"]
    for i, (_, r) in enumerate(raw.iterrows()):
        last = i == len(raw) - 1
        ax1.annotate(f"n={int(r['n']):,}", (max(r["mean_p"], 1e-5), max(r["fraud_rate"], 1e-5)),
                     textcoords="offset points", xytext=(4, -16) if last else (-7, 5),
                     ha="right" if not last else "center", fontsize=7.5, color="#555555")
    ax1.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
            xlabel="Mean predicted probability (score band)", ylabel="Observed fraud rate")
    ax1.set_title("A. Reliability on the test set (94 frauds)", loc="left", fontsize=11)
    ax1.legend(fontsize=8, frameon=False, loc="upper left")

    rcs = sorted(oof_by_rc, key=float)
    pct = np.array([100 * oof_by_rc[k]["pct_change"] for k in rcs])
    ci = np.array([[100 * x for x in oof_by_rc[k]["pct_change_ci"]] for k in rcs])
    x = np.arange(len(rcs))
    ax2.bar(x, pct, color="#E24A33", alpha=0.85, width=0.6)
    ax2.errorbar(x, pct, yerr=[pct - ci[:, 0], ci[:, 1] - pct], fmt="none", ecolor="#222222",
                 capsize=4, lw=1.2)
    for xi, v, lo in zip(x, pct, ci[:, 0]):
        ax2.text(xi, lo - 3, f"{v:.1f}%", ha="center", va="top", fontsize=8.5, color="#222222")
    ax2.axhline(0, color="#222222", lw=0.8)
    ax2.set_xticks(x, [f"{float(k):g}" for k in rcs])
    ax2.set_ylim(min(ci[:, 0]) - 14, 5)
    ax2.set(xlabel="Review cost per alert", ylabel="Cost change vs default 0.5 threshold (%)")
    ax2.set_title("B. Amount-aware rule on out-of-fold scores (379 frauds)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
