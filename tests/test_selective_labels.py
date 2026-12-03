import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from selective_labels import (  # noqa: E402
    build_shared_cv_splits,
    evaluate_dual_channel_costs,
    evaluate_ipw_and_coverage,
    evaluate_naive_bias,
    ipw_point_estimates,
    top_k_mask,
)


def test_top_k_mask_exact_count_and_deterministic_ties():
    scores = np.array([0.5, 0.5, 0.5, 0.1, 0.9])
    m1 = top_k_mask(scores, 0.4)
    m2 = top_k_mask(scores, 0.4)
    assert m1.sum() == 2
    assert np.array_equal(m1, m2)
    assert m1[4] and m1[0]


def test_shared_cv_splits_partition_all_indices_and_preserve_balance():
    y = np.r_[np.ones(25, dtype=int), np.zeros(975, dtype=int)]
    splits = build_shared_cv_splits(y, n_splits=5, seed=42)
    assert len(splits) == 5
    seen_val = []
    for tr_idx, va_idx in splits:
        assert len(np.intersect1d(tr_idx, va_idx)) == 0
        assert y[va_idx].sum() == 5
        seen_val.append(va_idx)
    assert np.array_equal(np.sort(np.concatenate(seen_val)), np.arange(len(y)))


def test_ht_precision_and_loss_are_exact_unbiased_over_all_subsets():
    # Exact enumeration over all 2^4 = 16 Bernoulli(eps) masks on a 4-row blocked set
    app_y, app_yf, app_miss_amt, m_flag = 3, 2, 100.0, 10
    blk_y = np.array([1, 1, 0, 0])
    blk_yf = np.array([1, 0, 0, 0])
    blk_miss_amt = np.array([0.0, 250.0, 0.0, 0.0])
    eps = 0.25

    p_true = (app_yf + blk_yf.sum()) / m_flag
    l_true = app_miss_amt + blk_miss_amt.sum()

    exp_p, exp_l = 0.0, 0.0
    for bits in range(16):
        mask = np.array([(bits >> j) & 1 for j in range(4)], dtype=bool)
        prob = (eps ** mask.sum()) * ((1 - eps) ** (4 - mask.sum()))
        _, p_hat, l_hat = ipw_point_estimates(
            app_y,
            app_yf,
            app_miss_amt,
            m_flag,
            float(blk_y[mask].sum()),
            float(blk_yf[mask].sum()),
            float(blk_miss_amt[mask].sum()),
            eps,
        )
        exp_p += prob * p_hat
        exp_l += prob * l_hat

    assert np.isclose(exp_p, p_true, atol=1e-12)
    assert np.isclose(exp_l, l_true, atol=1e-10)


def test_naive_bias_and_ipw_recover_ground_truth_on_synthetic_data():
    rng = np.random.default_rng(7)
    n, f_total = 20_000, 400
    y = np.zeros(n, dtype=bool)
    y[:f_total] = True
    rng.shuffle(y)
    amount = np.where(y, rng.exponential(100.0, n), rng.exponential(50.0, n))

    # Easy frauds (caught by both legacy and challenger) vs hard frauds
    easy = rng.random(n) < 0.6
    s_leg = rng.normal(0, 1, n) + np.where(y & easy, 5.0, 0.0)
    s_new = rng.normal(0, 1, n) + np.where(y & easy, 5.0, 0.0) + np.where(y & ~easy, 2.5, 0.0)

    naive = evaluate_naive_bias(y, s_leg, s_new, b=0.02, flag_frac=0.02, n_boot=300, seed=7)
    assert naive["bias_r"] < -0.10
    assert naive["ci_excludes_zero"]

    ipw = evaluate_ipw_and_coverage(
        y, amount, s_leg, s_new, b=0.02, flag_frac=0.02,
        eps_grid=(0.10, 0.20), n_mc=800, n_ci_trials=300, n_boot_inner=200, seed=7,
    )
    row_20 = ipw["by_eps"][1]
    assert abs(row_20["r_ipw_bias"]) < 0.01
    p_mc_se = row_20["p_ht_sd"] / np.sqrt(800)
    assert abs(row_20["p_ht_bias"]) < 3.5 * p_mc_se
    assert 0.88 <= row_20["cov_design_fpc"] <= 0.99

    costs = evaluate_dual_channel_costs(ipw, review_costs=(1.0, 5.0, 25.0))
    assert np.isclose(
        costs["c_r_star"],
        ipw["blocked_fraud_amount_total"] / ipw["m_blocked"],
        rtol=1e-12,
    )


def test_plots_render_cleanly(tmp_path):
    from selective_labels_plots import (
        plot_bias_and_ipw,
        plot_cost_tradeoff,
        plot_feedback_loop,
    )

    rng = np.random.default_rng(11)
    n, f_total = 10_000, 200
    y = np.zeros(n, dtype=bool)
    y[:f_total] = True
    rng.shuffle(y)
    amount = np.where(y, rng.exponential(100.0, n), rng.exponential(50.0, n))
    easy = rng.random(n) < 0.6
    s_leg = rng.normal(0, 1, n) + np.where(y & easy, 5.0, 0.0)
    s_new = rng.normal(0, 1, n) + np.where(y & easy, 5.0, 0.0) + np.where(y & ~easy, 2.5, 0.0)

    naive = evaluate_naive_bias(y, s_leg, s_new, b=0.02, flag_frac=0.02, n_boot=100, seed=11)
    ipw = evaluate_ipw_and_coverage(
        y, amount, s_leg, s_new, b=0.02, flag_frac=0.02,
        n_mc=60, n_ci_trials=40, n_boot_inner=50, seed=11,
    )
    costs = evaluate_dual_channel_costs(ipw)

    p1 = plot_bias_and_ipw(naive, ipw, tmp_path / "fig1.png")
    p2 = plot_cost_tradeoff(costs, {3: 8.5, 4: 9.2, 5: 10.1, 8: 11.4}, tmp_path / "fig2.png")
    fake_fb = {
        "full_data_model": {
            "oof_pr_auc": 0.84, "r_true_overall": 0.89,
            "r_on_blocked_frauds": 0.99, "r_on_approved_frauds": 0.74,
            "missed_fraud_amount": 9700.0,
            "top_0_15pct": {
                "r_true_overall": 0.81, "r_on_blocked_frauds": 0.97,
                "p_true_overall": 0.92, "missed_fraud_amount": 14890.0,
            },
            "thr_0_5": {
                "r_true_overall": 0.78, "r_on_blocked_frauds": 0.96,
                "false_alarms": 20, "total_cost": 17377.0,
            },
        },
        "approved_only_model": {
            "oof_pr_auc": 0.80, "r_true_overall": 0.89,
            "r_on_blocked_frauds": 0.99, "r_on_approved_frauds": 0.74,
            "missed_fraud_amount": 9600.0,
            "top_0_15pct": {
                "r_true_overall": 0.76, "r_on_blocked_frauds": 0.92,
                "p_true_overall": 0.87, "missed_fraud_amount": 16655.0,
            },
            "thr_0_5": {
                "r_true_overall": 0.75, "r_on_blocked_frauds": 0.91,
                "false_alarms": 51, "total_cost": 18720.0,
            },
        },
        "delta_approved_minus_full": {
            "oof_pr_auc": -0.04, "r_true_overall": 0.002,
            "r_on_blocked_frauds": 0.0, "r_on_approved_frauds": 0.005,
            "extra_missed_fraud_amount": -100.0,
            "top_0_15pct_r_overall": -0.042, "top_0_15pct_r_blocked": -0.051,
            "top_0_15pct_precision": -0.048, "top_0_15pct_extra_missed_amount": 1765.0,
            "thr_0_5_r_overall": -0.036, "thr_0_5_r_blocked": -0.054,
            "thr_0_5_extra_false_alarms": 31, "thr_0_5_extra_total_cost": 1343.0,
        },
    }
    p3 = plot_feedback_loop(fake_fb, tmp_path / "fig3.png")
    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 10_000


def test_naive_bias_matches_exact_decomposition_identity():
    rng = np.random.default_rng(19)
    n, f_total = 5_000, 100
    y = np.zeros(n, dtype=bool)
    y[:f_total] = True
    rng.shuffle(y)
    s_leg = rng.normal(0, 1, n) + np.where(y, 2.0, 0.0)
    s_new = rng.normal(0, 1, n) + np.where(y, 3.0, 0.0)

    res = evaluate_naive_bias(y, s_leg, s_new, b=0.05, flag_frac=0.05, n_boot=100, seed=19)
    expected_bias = -res["legacy_catch_rate"] * (res["r_on_blocked"] - res["r_on_approved"])
    assert np.isclose(res["bias_r"], expected_bias, atol=1e-12)


def test_ipw_point_estimates_handles_zero_explored_frauds():
    r_hat, p_hat, l_hat = ipw_point_estimates(
        app_y=20,
        app_yf=15,
        app_miss_amt=420.0,
        m_flag=100,
        k_f=0.0,
        k_yf=0.0,
        k_miss_amt=0.0,
        eps=0.05,
    )
    assert np.isclose(r_hat, 15 / 20, atol=1e-12)
    assert np.isclose(p_hat, 15 / 100, atol=1e-12)
    assert np.isclose(l_hat, 420.0, atol=1e-12)


def test_dual_channel_cost_ratio_is_invariant_to_epsilon():
    fake_ipw = {
        "m_blocked": 2_000,
        "blocked_fraud_amount_total": 20_000.0,
        "by_eps": [
            {"eps": 0.02, "r_ipw_sd": 0.04, "p_ht_sd": 0.01},
            {"eps": 0.05, "r_ipw_sd": 0.025, "p_ht_sd": 0.006},
            {"eps": 0.10, "r_ipw_sd": 0.018, "p_ht_sd": 0.004},
        ],
    }
    costs = evaluate_dual_channel_costs(fake_ipw, review_costs=(5.0, 10.0, 25.0))
    assert np.isclose(costs["c_r_star"], 10.0, atol=1e-12)
    for row in costs["by_eps"]:
        ch_a = row["channel_a_release_daily"]
        assert np.isclose(row["channel_b_review_daily"]["c_r=5"] / ch_a, 0.5, atol=1e-12)
        assert np.isclose(row["channel_b_review_daily"]["c_r=10"] / ch_a, 1.0, atol=1e-12)
        assert np.isclose(row["channel_b_review_daily"]["c_r=25"] / ch_a, 2.5, atol=1e-12)
        assert row["cheaper_channel_by_cr"]["c_r=5"] == "Channel B (Review)"
        assert row["cheaper_channel_by_cr"]["c_r=25"] == "Channel A (Release)"


