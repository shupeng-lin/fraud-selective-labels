"""Helper functions for counterfactual evaluation under selective labels.

Kept in a separate module so the notebook stays readable and the estimators
can be tested on their own (see tests/test_selective_labels.py). Covers:
  - shared stratified 5-fold cross-fitting for the simulated legacy rule
    (logistic regression on Amount + V1..Vk) and LightGBM challenger;
  - approved-only evaluation bias and paired bootstrap confidence intervals;
  - randomised exploration with Horvitz-Thompson and Hajek IPW estimators;
  - finite-population Bernoulli bootstrap confidence interval coverage;
  - exploration cost comparison (random release vs. proactive review) and
    approved-only retraining checks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_utils import load_data

V_COLS = [f"V{i}" for i in range(1, 29)]
CHALLENGER_FEATURE_COLS = V_COLS + ["log_amount"]
DEFAULT_EPS_GRID = (0.01, 0.02, 0.05, 0.10, 0.20)
DEFAULT_REVIEW_COSTS = (1.0, 5.0, 25.0)
DATA_SPAN_DAYS = 2.0  # OpenML 1597 covers two days of European card transactions


def load_deduped_dataset(data_home: str | Path) -> pd.DataFrame:
    """Load OpenML 1597, drop exact duplicates, and add log_amount (matching baseline)."""
    df = load_data(str(data_home)).drop_duplicates().reset_index(drop=True)
    df["log_amount"] = np.log1p(df["Amount"].astype(float))
    return df


def top_k_mask(scores: np.ndarray, frac: float) -> np.ndarray:
    """Deterministic exact top-`frac` boolean mask, breaking ties by index."""
    scores = np.asarray(scores, dtype=float)
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    n = scores.size
    k = max(1, int(round(n * frac)))
    order = np.lexsort((np.arange(n), -scores))
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def build_shared_cv_splits(
    y: np.ndarray, n_splits: int = 5, seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shared stratified folds reused by both legacy and challenger models."""
    y = np.asarray(y, dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def make_challenger_lgbm(seed: int = 42) -> lgb.LGBMClassifier:
    """Regularized deterministic LightGBM matching the baseline notebook."""
    return lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.02,
        num_leaves=15,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        n_jobs=1,
        verbose=-1,
    )


def fit_oof_legacy_scores(
    df: pd.DataFrame,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    k: int,
) -> np.ndarray:
    """Out-of-fold legacy scores using Amount + first k PCA components V1..Vk."""
    if not (1 <= k <= 28):
        raise ValueError(f"k must be between 1 and 28, got {k}")
    cols = ["Amount"] + [f"V{i}" for i in range(1, k + 1)]
    X = df[cols].to_numpy(dtype=float)
    y = df["Class"].to_numpy(dtype=int)

    oof = np.full(len(df), np.nan, dtype=float)
    for tr_idx, va_idx in splits:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000),
        )
        pipe.fit(X[tr_idx], y[tr_idx])
        oof[va_idx] = pipe.predict_proba(X[va_idx])[:, 1]
    assert not np.isnan(oof).any(), "Missing out-of-fold predictions in legacy model"
    return oof


def fit_oof_challenger_scores(
    df: pd.DataFrame,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
    train_keep_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Out-of-fold regularized deterministic LightGBM scores on V1..V28 + log_amount.

    If `train_keep_mask` is supplied (e.g. approved-only rows for feedback-loop
    analysis), each fold trains only on training rows where `train_keep_mask` is True
    while still scoring every row in the validation fold.
    """
    X = df[CHALLENGER_FEATURE_COLS].to_numpy(dtype=float)
    y = df["Class"].to_numpy(dtype=int)
    if train_keep_mask is not None:
        train_keep_mask = np.asarray(train_keep_mask, dtype=bool)

    oof = np.full(len(df), np.nan, dtype=float)
    for tr_idx, va_idx in splits:
        eff_tr = tr_idx[train_keep_mask[tr_idx]] if train_keep_mask is not None else tr_idx
        model = make_challenger_lgbm(seed=seed)
        model.fit(X[eff_tr], y[eff_tr])
        oof[va_idx] = model.predict_proba(X[va_idx])[:, 1]
    assert not np.isnan(oof).any(), "Missing out-of-fold predictions in challenger model"
    return oof


def baseline_diagnostics(
    df: pd.DataFrame,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    legacy_scores_by_k: dict[int, np.ndarray],
    challenger_scores: np.ndarray,
    k_primary: int = 3,
    b_primary: float = 0.01,
    flag_frac: float = 0.01,
) -> dict:
    """Summarise fold balance, legacy fraud capture rates, and full-data challenger metrics."""
    y = df["Class"].to_numpy(dtype=bool)
    amount = df["Amount"].to_numpy(dtype=float)
    n = len(df)
    f_total = int(y.sum())

    fold_summary = [
        {
            "fold": f_idx,
            "rows": int(len(va_idx)),
            "frauds": int(y[va_idx].sum()),
            "fraud_rate": float(y[va_idx].mean()),
        }
        for f_idx, (_, va_idx) in enumerate(splits, start=1)
    ]

    amt_blk = top_k_mask(amount, b_primary)
    pure_amt_catch = float((y & amt_blk).sum() / f_total)

    legacy_table = {}
    for k, s_leg in legacy_scores_by_k.items():
        blk = top_k_mask(s_leg, b_primary)
        f_blk = int((y & blk).sum())
        legacy_table[str(k)] = {
            "m_blocked": int(blk.sum()),
            "frauds_blocked": f_blk,
            "legacy_catch_rate": float(f_blk / f_total),
            "in_30_60_target": bool(0.30 <= (f_blk / f_total) <= 0.60),
            "oof_pr_auc": float(average_precision_score(y, s_leg)),
        }

    flag = top_k_mask(challenger_scores, flag_frac)
    r_true = float((y & flag).sum() / f_total)
    p_true = float((y & flag).sum() / flag.sum())
    missed_amt = float(amount[y & ~flag].sum())

    return {
        "n_rows": n,
        "n_frauds": f_total,
        "folds": fold_summary,
        "pure_amount_top_1pct_catch": pure_amt_catch,
        "k_primary": k_primary,
        "b_primary": b_primary,
        "flag_frac": flag_frac,
        "legacy_by_k": legacy_table,
        "challenger_ground_truth": {
            "oof_pr_auc": float(average_precision_score(y, challenger_scores)),
            "oof_roc_auc": float(roc_auc_score(y, challenger_scores)),
            "m_flagged": int(flag.sum()),
            "frauds_flagged": int((y & flag).sum()),
            "r_true": r_true,
            "p_true": p_true,
            "missed_fraud_amount": missed_amt,
        },
    }


def evaluate_naive_bias(
    y: np.ndarray,
    s_legacy: np.ndarray,
    s_challenger: np.ndarray,
    b: float = 0.01,
    flag_frac: float = 0.01,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Quantify approved-only naive bias with a paired fraud-row bootstrap 95% CI."""
    y = np.asarray(y, dtype=bool)
    blk = top_k_mask(s_legacy, b)
    app = ~blk
    flag = top_k_mask(s_challenger, flag_frac)

    f_total = int(y.sum())
    f_blk = int((y & blk).sum())
    f_app = int((y & app).sum())

    r_true = float((y & flag).sum() / f_total)
    p_true = float((y & flag).sum() / flag.sum())

    r_on_blocked = float((y & blk & flag).sum() / f_blk) if f_blk > 0 else float("nan")
    r_naive = float((y & app & flag).sum() / f_app) if f_app > 0 else float("nan")
    app_flagged = int((app & flag).sum())
    p_naive = float((y & app & flag).sum() / app_flagged) if app_flagged > 0 else float("nan")

    bias_r = r_naive - r_true
    bias_p = p_naive - p_true

    # Paired bootstrap over all fraud rows for 95% CI of (R_naive - R_true)
    rng = np.random.default_rng(seed)
    fraud_idx = np.flatnonzero(y)
    f_blk_vec = blk[fraud_idx]
    f_flag_vec = flag[fraud_idx]
    b_idx = rng.integers(0, f_total, size=(n_boot, f_total))
    bf_blk = f_blk_vec[b_idx]
    bf_flg = f_flag_vec[b_idx]
    r_true_b = bf_flg.mean(axis=1)
    app_den = (~bf_blk).sum(axis=1)
    valid = app_den > 0
    r_naive_b = ((~bf_blk) & bf_flg).sum(axis=1)[valid] / app_den[valid]
    diff_b = r_naive_b - r_true_b[valid]
    ci_lo, ci_hi = np.percentile(diff_b, [2.5, 97.5])

    return {
        "b": float(b),
        "m_blocked": int(blk.sum()),
        "f_total": f_total,
        "f_blocked": f_blk,
        "f_approved": f_app,
        "legacy_catch_rate": float(f_blk / f_total),
        "r_true": r_true,
        "r_naive": r_naive,
        "r_on_blocked": r_on_blocked,
        "r_on_approved": r_naive,
        "bias_r": float(bias_r),
        "bias_r_ci_95": [float(ci_lo), float(ci_hi)],
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "p_true": p_true,
        "p_naive": p_naive,
        "bias_p": float(bias_p),
    }


def ipw_point_estimates(
    app_y: int,
    app_yf: int,
    app_miss_amt: float,
    m_flag: int,
    k_f: float,
    k_yf: float,
    k_miss_amt: float,
    eps: float,
) -> tuple[float, float, float]:
    """Single-draw Hajek recall (R_IPW), Horvitz-Thompson precision (P_HT) & missed loss (L_HT)."""
    num = app_yf + k_yf / eps
    den = max(app_y + k_f / eps, 1e-12)
    r_ipw = num / den
    p_ht = num / m_flag
    l_ht = app_miss_amt + k_miss_amt / eps
    return float(r_ipw), float(p_ht), float(l_ht)


def evaluate_ipw_and_coverage(
    y: np.ndarray,
    amount: np.ndarray,
    s_legacy: np.ndarray,
    s_challenger: np.ndarray,
    b: float = 0.01,
    flag_frac: float = 0.01,
    eps_grid: Sequence[float] = DEFAULT_EPS_GRID,
    n_mc: int = 1000,
    n_ci_trials: int = 1000,
    n_boot_inner: int = 400,
    seed: int = 42,
) -> dict:
    """Monte Carlo IPW/HT accuracy and 95% CI coverage calibration across exploration rates."""
    y = np.asarray(y, dtype=bool)
    amount = np.asarray(amount, dtype=float)
    n = len(y)
    blk = top_k_mask(s_legacy, b)
    app = ~blk
    flag = top_k_mask(s_challenger, flag_frac)

    m_blk = int(blk.sum())
    m_flag = int(flag.sum())
    f_total = int(y.sum())

    r_true = float((y & flag).sum() / f_total)
    p_true = float((y & flag).sum() / m_flag)
    l_true = float(amount[y & ~flag].sum())

    app_y = int((y & app).sum())
    app_yf = int((y & app & flag).sum())
    app_miss_amt = float(amount[y & app & ~flag].sum())
    app_f_flags = flag[y & app].astype(float)

    blk_y = y[blk].astype(int)
    blk_yf = (y[blk] & flag[blk]).astype(int)
    blk_missed_f = (y[blk] & ~flag[blk]).astype(int)
    blk_miss_amt = np.where(y[blk] & ~flag[blk], amount[blk], 0.0)
    blk_fraud_amt_total = float(amount[y & blk].sum())
    blk_missed_total = int(blk_missed_f.sum())

    rng = np.random.default_rng(seed)
    rows = []

    for eps in eps_grid:
        r_ests = np.empty(n_mc, dtype=float)
        p_ests = np.empty(n_mc, dtype=float)
        l_ests = np.empty(n_mc, dtype=float)
        k_frauds = np.empty(n_mc, dtype=float)
        k_missed = np.empty(n_mc, dtype=float)
        w_sum_ratios = np.empty(n_mc, dtype=float)

        cov_design_fpc = 0
        cov_all_obs_fraud = 0
        # Track conditional undercoverage split by explored missed frauds
        low_miss_trials = 0
        low_miss_covered = 0
        high_miss_trials = 0
        high_miss_covered = 0
        below_ci = 0
        above_ci = 0
        expected_missed_f = blk_missed_total * eps

        for m in range(n_mc):
            exp = rng.random(m_blk) < eps
            m_exp = int(exp.sum())
            k_f = int(blk_y[exp].sum())
            k_yf = int(blk_yf[exp].sum())
            k_mf = int(blk_missed_f[exp].sum())
            k_ma = float(blk_miss_amt[exp].sum())

            r_hat, p_hat, l_hat = ipw_point_estimates(
                app_y, app_yf, app_miss_amt, m_flag, k_f, k_yf, k_ma, eps
            )
            r_ests[m] = r_hat
            p_ests[m] = p_hat
            l_ests[m] = l_hat
            k_frauds[m] = k_f
            k_missed[m] = k_mf
            w_sum_ratios[m] = ((n - m_blk) + m_exp / eps) / n

            if m < n_ci_trials:
                # Method A: finite-population Bernoulli(eps) bootstrap matching the
                # exploration design. Scale observed blocked counts by 1/eps and
                # re-draw independent Bernoulli(eps) indicators, preserving the exact
                # design variance k*(1 - eps) without ad-hoc rescaling.
                if m_exp >= 1:
                    n_caught_hat = min(m_blk, int(round(k_yf / eps)))
                    n_missed_hat = min(m_blk - n_caught_hat, int(round(k_mf / eps)))
                    b_caught = rng.binomial(n_caught_hat, eps, size=n_boot_inner).astype(float)
                    b_missed = rng.binomial(n_missed_hat, eps, size=n_boot_inner).astype(float)
                    b_f = b_caught + b_missed
                    den_a = np.maximum(app_y + b_f / eps, 1e-12)
                    rb_fpc = (app_yf + b_caught / eps) / den_a
                    lo_a, hi_a = np.percentile(rb_fpc, [2.5, 97.5])
                    covered_a = bool(lo_a <= r_true <= hi_a)
                    if covered_a:
                        cov_design_fpc += 1
                    elif r_true < lo_a:
                        below_ci += 1
                    else:
                        above_ci += 1

                    if k_mf < expected_missed_f:
                        low_miss_trials += 1
                        low_miss_covered += int(covered_a)
                    else:
                        high_miss_trials += 1
                        high_miss_covered += int(covered_a)

                # Method B: Naive bootstrap over all observed fraud rows (control only)
                obs_f_total = app_y + k_f
                # 4 types among observed fraud rows: (app caught, app missed, blk caught, blk missed)
                counts_b = np.array([app_yf, app_y - app_yf, k_yf, k_mf], dtype=float)
                draws_b = rng.multinomial(obs_f_total, counts_b / obs_f_total, size=n_boot_inner)
                num_b = draws_b[:, 0] + draws_b[:, 2] / eps
                den_b = np.maximum(
                    draws_b[:, 0] + draws_b[:, 1] + (draws_b[:, 2] + draws_b[:, 3]) / eps,
                    1e-12,
                )
                rb_b = num_b / den_b
                lo_b, hi_b = np.percentile(rb_b, [2.5, 97.5])
                if lo_b <= r_true <= hi_b:
                    cov_all_obs_fraud += 1

        cov_a = cov_design_fpc / n_ci_trials
        cov_b = cov_all_obs_fraud / n_ci_trials
        cov_a_se = float(np.sqrt(cov_a * (1.0 - cov_a) / n_ci_trials))
        rows.append(
            {
                "eps": float(eps),
                "expected_explored_frauds": float(k_frauds.mean()),
                "expected_explored_missed_frauds": float(k_missed.mean()),
                "weight_sum_ratio_mean": float(w_sum_ratios.mean()),
                "r_ipw_mean": float(r_ests.mean()),
                "r_ipw_bias": float(r_ests.mean() - r_true),
                "r_ipw_sd": float(r_ests.std()),
                "r_ipw_rmse": float(np.sqrt(np.mean((r_ests - r_true) ** 2))),
                "p_ht_mean": float(p_ests.mean()),
                "p_ht_bias": float(p_ests.mean() - p_true),
                "p_ht_sd": float(p_ests.std()),
                "l_ht_mean": float(l_ests.mean()),
                "l_ht_rel_bias": float((l_ests.mean() - l_true) / max(l_true, 1e-9)),
                "cov_design_fpc": float(cov_a),
                "cov_design_fpc_mc_se": cov_a_se,
                "cov_all_obs_fraud": float(cov_b),
                "miss_true_below_ci_rate": float(below_ci / n_ci_trials),
                "miss_true_above_ci_rate": float(above_ci / n_ci_trials),
                "cov_when_explored_missed_lt_exp": (
                    float(low_miss_covered / low_miss_trials) if low_miss_trials > 0 else float("nan")
                ),
                "cov_when_explored_missed_ge_exp": (
                    float(high_miss_covered / high_miss_trials) if high_miss_trials > 0 else float("nan")
                ),
            }
        )

    return {
        "b": float(b),
        "m_blocked": m_blk,
        "m_flagged": m_flag,
        "blocked_frauds_total": int(blk_y.sum()),
        "blocked_missed_frauds_total": blk_missed_total,
        "blocked_fraud_amount_total": blk_fraud_amt_total,
        "r_true": r_true,
        "p_true": p_true,
        "l_true": l_true,
        "n_mc": n_mc,
        "n_ci_trials": n_ci_trials,
        "n_boot_inner": n_boot_inner,
        "by_eps": rows,
    }


def evaluate_dual_channel_costs(
    ipw_summary: dict,
    review_costs: Sequence[float] = DEFAULT_REVIEW_COSTS,
    span_days: float = DATA_SPAN_DAYS,
    target_sd: float = 0.03,
) -> dict:
    """Daily exploration cost comparison (release vs. review) and break-even review cost c_r*."""
    m_blk = ipw_summary["m_blocked"]
    blk_fraud_amt = ipw_summary["blocked_fraud_amount_total"]
    c_r_star = float(blk_fraud_amt / m_blk)

    cost_rows = []
    for r in ipw_summary["by_eps"]:
        eps = r["eps"]
        ch_a_daily = float(eps * blk_fraud_amt / span_days)
        ch_b_daily = {f"c_r={c:g}": float(eps * m_blk * c / span_days) for c in review_costs}
        cost_rows.append(
            {
                "eps": eps,
                "r_ipw_sd": r["r_ipw_sd"],
                "p_ht_sd": r["p_ht_sd"],
                "channel_a_release_daily": ch_a_daily,
                "channel_b_review_daily": ch_b_daily,
                "cheaper_channel_by_cr": {
                    f"c_r={c:g}": ("Channel B (Review)" if c < c_r_star else "Channel A (Release)")
                    for c in review_costs
                },
            }
        )

    # Interpolate min epsilon achieving target_sd using analytical sqrt((1-eps)/eps) scaling
    # calibrated at eps=0.10 (and confirm against observed grid).
    row_10 = next(r for r in ipw_summary["by_eps"] if np.isclose(r["eps"], 0.10))
    c_scale = row_10["r_ipw_sd"] / np.sqrt((1.0 - 0.10) / 0.10)
    # c_scale * sqrt((1 - eps)/eps) = target_sd => eps = 1 / (1 + (target_sd / c_scale)^2)
    eps_min_for_target_sd = float(1.0 / (1.0 + (target_sd / c_scale) ** 2))
    grid_meeting_target = [r["eps"] for r in ipw_summary["by_eps"] if r["r_ipw_sd"] <= target_sd]

    return {
        "m_blocked": m_blk,
        "blocked_fraud_amount_total": blk_fraud_amt,
        "span_days": span_days,
        "c_r_star": c_r_star,
        "target_sd": target_sd,
        "estimated_min_eps_for_target_sd": eps_min_for_target_sd,
        "lowest_tested_eps_meeting_target_sd": (
            float(min(grid_meeting_target)) if grid_meeting_target else None
        ),
        "by_eps": cost_rows,
    }


def evaluate_feedback_loop(
    df: pd.DataFrame,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    s_legacy: np.ndarray,
    s_full_challenger: np.ndarray,
    k_legacy: int = 3,
    b: float = 0.01,
    flag_frac: float = 0.01,
    seed: int = 42,
) -> dict:
    """Retrain the challenger strictly on legacy-approved rows (no exploration).

    To guarantee zero leakage from the outer validation fold into the approved-only
    training mask, each outer training fold runs an inner 4-fold stratified CV of the
    legacy model (`Amount + V1..Vk`) to determine which training rows the legacy policy
    would have blocked, and drops those rows before fitting the challenger.
    """
    y = df["Class"].to_numpy(dtype=bool)
    y_int = y.astype(int)
    amount = df["Amount"].to_numpy(dtype=float)
    blk = top_k_mask(s_legacy, b)
    app = ~blk

    X_chal = df[CHALLENGER_FEATURE_COLS].to_numpy(dtype=float)
    legacy_cols = ["Amount"] + [f"V{i}" for i in range(1, k_legacy + 1)]
    X_leg = df[legacy_cols].to_numpy(dtype=float)

    s_app_only = np.full(len(df), np.nan, dtype=float)
    inner_blocked_frauds = []
    for f_idx, (tr_idx, va_idx) in enumerate(splits):
        inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + f_idx)
        inner_oof = np.full(len(tr_idx), np.nan, dtype=float)
        for itr, iva in inner_skf.split(np.zeros(len(tr_idx)), y_int[tr_idx]):
            pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            pipe.fit(X_leg[tr_idx[itr]], y_int[tr_idx[itr]])
            inner_oof[iva] = pipe.predict_proba(X_leg[tr_idx[iva]])[:, 1]
        tr_blk = top_k_mask(inner_oof, b)
        eff_tr = tr_idx[~tr_blk]
        inner_blocked_frauds.append(int((y[tr_idx] & tr_blk).sum()))

        model = make_challenger_lgbm(seed=seed)
        model.fit(X_chal[eff_tr], y_int[eff_tr])
        s_app_only[va_idx] = model.predict_proba(X_chal[va_idx])[:, 1]
    assert not np.isnan(s_app_only).any(), "Missing out-of-fold predictions in feedback-loop model"

    def _metrics_at_frac(scores: np.ndarray, frac: float) -> dict:
        flag = top_k_mask(scores, frac)
        return {
            "alerts": int(flag.sum()),
            "r_true_overall": float((y & flag).sum() / y.sum()),
            "p_true_overall": float((y & flag).sum() / flag.sum()),
            "r_on_blocked_frauds": float((y & blk & flag).sum() / (y & blk).sum()),
            "r_on_approved_frauds": float((y & app & flag).sum() / (y & app).sum()),
            "missed_fraud_amount": float(amount[y & ~flag].sum()),
        }

    def _metrics_at_thr(scores: np.ndarray, thr: float = 0.5, review_cost: float = 5.0) -> dict:
        flag = scores >= thr
        fa = int((~y & flag).sum())
        miss_amt = float(amount[y & ~flag].sum())
        total_cost = float(fa * review_cost + (y & flag).sum() * review_cost + miss_amt)
        return {
            "threshold": float(thr),
            "review_cost": float(review_cost),
            "alerts": int(flag.sum()),
            "false_alarms": fa,
            "r_true_overall": float((y & flag).sum() / y.sum()),
            "r_on_blocked_frauds": float((y & blk & flag).sum() / (y & blk).sum()),
            "r_on_approved_frauds": float((y & app & flag).sum() / (y & app).sum()),
            "missed_fraud_amount": miss_amt,
            "total_cost": total_cost,
        }

    def _full_summary(scores: np.ndarray) -> dict:
        m100 = _metrics_at_frac(scores, flag_frac)
        m015 = _metrics_at_frac(scores, 0.0015)
        m_thr = _metrics_at_thr(scores, thr=0.5, review_cost=5.0)
        return {
            "oof_pr_auc": float(average_precision_score(y, scores)),
            "oof_roc_auc": float(roc_auc_score(y, scores)),
            **m100,
            "top_0_15pct": m015,
            "thr_0_5": m_thr,
        }

    m_full = _full_summary(s_full_challenger)
    m_app = _full_summary(s_app_only)
    return {
        "k_legacy": int(k_legacy),
        "b": float(b),
        "mean_inner_blocked_frauds_per_fold": float(np.mean(inner_blocked_frauds)),
        "full_data_model": m_full,
        "approved_only_model": m_app,
        "approved_only_scores": s_app_only,
        "delta_approved_minus_full": {
            "oof_pr_auc": float(m_app["oof_pr_auc"] - m_full["oof_pr_auc"]),
            "r_true_overall": float(m_app["r_true_overall"] - m_full["r_true_overall"]),
            "r_on_blocked_frauds": float(
                m_app["r_on_blocked_frauds"] - m_full["r_on_blocked_frauds"]
            ),
            "r_on_approved_frauds": float(
                m_app["r_on_approved_frauds"] - m_full["r_on_approved_frauds"]
            ),
            "extra_missed_fraud_amount": float(
                m_app["missed_fraud_amount"] - m_full["missed_fraud_amount"]
            ),
            "top_0_15pct_r_overall": float(
                m_app["top_0_15pct"]["r_true_overall"] - m_full["top_0_15pct"]["r_true_overall"]
            ),
            "top_0_15pct_r_blocked": float(
                m_app["top_0_15pct"]["r_on_blocked_frauds"]
                - m_full["top_0_15pct"]["r_on_blocked_frauds"]
            ),
            "top_0_15pct_precision": float(
                m_app["top_0_15pct"]["p_true_overall"] - m_full["top_0_15pct"]["p_true_overall"]
            ),
            "top_0_15pct_extra_missed_amount": float(
                m_app["top_0_15pct"]["missed_fraud_amount"]
                - m_full["top_0_15pct"]["missed_fraud_amount"]
            ),
            "thr_0_5_r_overall": float(
                m_app["thr_0_5"]["r_true_overall"] - m_full["thr_0_5"]["r_true_overall"]
            ),
            "thr_0_5_r_blocked": float(
                m_app["thr_0_5"]["r_on_blocked_frauds"] - m_full["thr_0_5"]["r_on_blocked_frauds"]
            ),
            "thr_0_5_extra_false_alarms": int(
                m_app["thr_0_5"]["false_alarms"] - m_full["thr_0_5"]["false_alarms"]
            ),
            "thr_0_5_extra_total_cost": float(
                m_app["thr_0_5"]["total_cost"] - m_full["thr_0_5"]["total_cost"]
            ),
        },
    }
