import numpy as np
import pandas as pd

from calibration_utils import (Isotonic, Platt, band_table, cost_diff_ci, cost_ratio_ci, ece,
                               plot_calibration)
from fraud_utils import alert_costs


def _calibrated_sample(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.01, 0.99, n)
    y = (rng.uniform(size=n) < s).astype(int)
    return s, y


def test_platt_leaves_calibrated_scores_almost_unchanged():
    s, y = _calibrated_sample()
    p = Platt().fit(s, y).predict(s)
    assert np.all((p > 0) & (p < 1))
    assert np.max(np.abs(p - s)) < 0.03


def test_platt_corrects_overconfident_scores():
    s, y = _calibrated_sample()
    logit = np.log(s / (1 - s))
    overconfident = 1 / (1 + np.exp(-2 * logit))  # log-odds doubled
    p = Platt().fit(overconfident, y).predict(overconfident)
    assert np.max(np.abs(p - s)) < 0.03


def test_isotonic_is_monotone_and_bounded():
    s, y = _calibrated_sample(n=5000)
    grid = np.linspace(0, 1, 101)
    p = Isotonic().fit(s, y).predict(grid)
    assert np.all(np.diff(p) >= 0)
    assert p.min() >= 0 and p.max() <= 1


def test_ece_is_zero_when_each_band_matches_its_fraud_rate():
    p = np.array([0.0005] * 4 + [0.5] * 4)
    y = np.array([0, 0, 0, 0, 1, 1, 0, 0])
    assert ece(y, p) < 1e-3  # band 1 off by 0.0005, band 2 exact


def test_ece_hand_computed():
    # one band: mean p 0.2, observed rate 0.5 -> |0.2 - 0.5| = 0.3
    p = np.array([0.2, 0.2])
    y = np.array([1, 0])
    assert np.isclose(ece(y, p), 0.3)


def test_band_table_counts_add_up():
    s, y = _calibrated_sample(n=3000)
    t = band_table(y, s)
    assert t["n"].sum() == len(s)
    assert t["frauds"].sum() == y.sum()
    assert np.all(np.diff(t["mean_p"].to_numpy()) > 0)


def _policy_example():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
    amount = np.array([500.0, 3.0, 80.0, 900.0, 20.0, 5.0, 60.0, 2.0, 1200.0, 30.0])
    flags = np.array([1, 0, 1, 1, 0, 0, 0, 0, 1, 0], bool)
    ref = np.array([1, 1, 0, 0, 0, 1, 0, 0, 0, 0], bool)
    return y, amount, flags, ref


def test_cost_diff_matches_alert_costs_and_ci_contains_point():
    y, amount, flags, ref = _policy_example()
    d, lo, hi = cost_diff_ci(y, amount, flags, ref, rc=5, n_boot=500)
    expected = (alert_costs(y, amount, flags, 5)["total_cost"]
                - alert_costs(y, amount, ref, 5)["total_cost"])
    assert np.isclose(d, expected)
    assert lo <= d <= hi


def test_cost_ratio_point_estimate_and_identity():
    y, amount, flags, ref = _policy_example()
    r, lo, hi = cost_ratio_ci(y, amount, flags, ref, rc=5, n_boot=500)
    expected = (alert_costs(y, amount, flags, 5)["total_cost"]
                / alert_costs(y, amount, ref, 5)["total_cost"] - 1)
    assert np.isclose(r, expected)
    assert lo <= r <= hi
    assert cost_ratio_ci(y, amount, ref, ref, rc=5, n_boot=50) == (0.0, 0.0, 0.0)


def test_cost_ratio_is_invariant_to_currency_scaling():
    y, amount, flags, ref = _policy_example()
    base = cost_ratio_ci(y, amount, flags, ref, rc=5, n_boot=300, seed=1)
    scaled = cost_ratio_ci(y, amount * 7.8, flags, ref, rc=5 * 7.8, n_boot=300, seed=1)
    assert np.allclose(base, scaled)


def test_calibration_plot_renders(tmp_path):
    s, y = _calibrated_sample(n=3000)
    bands = {"Uncalibrated": band_table(y, s), "Platt (crossfit)": band_table(y, s)}
    oof = {1: {"pct_change": -0.6, "pct_change_ci": [-0.8, -0.4]},
           5: {"pct_change": -0.3, "pct_change_ci": [-0.5, -0.1]}}
    out = plot_calibration(bands, oof, tmp_path / "fig.png")
    assert out.exists() and out.stat().st_size > 10_000
