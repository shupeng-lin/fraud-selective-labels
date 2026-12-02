import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from fraud_utils import alert_costs, best_threshold, bootstrap_ci, paired_bootstrap_ci  # noqa: E402


def test_alert_costs_counts_each_outcome():
    y = [1, 1, 0, 0]
    amount = [100, 40, 10, 10]
    flags = [True, False, True, False]  # one fraud caught, one missed, one false alarm
    r = alert_costs(y, amount, flags, review_cost=5)
    assert (r["frauds_caught"], r["frauds_missed"], r["false_alarms"]) == (1, 1, 1)
    assert r["review_cost"] == 10      # two alerts reviewed
    assert r["missed_fraud_loss"] == 40
    assert r["total_cost"] == 50


def test_best_threshold_flags_only_when_worth_it():
    # One large fraud with a low score: flagging it is worth one false alarm at review cost 5.
    y = np.array([1, 0, 0])
    amount = np.array([500, 10, 10])
    scores = np.array([0.3, 0.2, 0.01])
    t = best_threshold(y, amount, scores, review_cost=5, thresholds=[0.1, 0.25, 0.5])
    assert t == 0.25


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(30), np.zeros(970)]
    s = np.r_[rng.normal(2, 1, 30), rng.normal(0, 1, 970)]
    est, lo, hi = bootstrap_ci(y, s, n_boot=200)
    assert lo <= est <= hi


def test_paired_bootstrap_ci_detects_better_model():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(40), np.zeros(960)]
    s_good = np.r_[rng.normal(2.5, 1, 40), rng.normal(0, 1, 960)]
    s_weak = np.r_[rng.normal(0.5, 1, 40), rng.normal(0, 1, 960)]
    diff, lo, hi = paired_bootstrap_ci(y, s_good, s_weak, n_boot=200, seed=1)
    assert lo > 0 and lo <= diff <= hi
