"""Plotting functions for the selective-labels evaluation notebook."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Colours matched to notebooks/fraud_detection.ipynb
C_CHARCOAL = "#222222"
C_BLUE = "#348ABD"
C_RED = "#E24A33"
C_GREEN = "#2E8B57"
C_AMBER = "#D9822B"
C_PURPLE = "#7A68A6"
C_GRAY = "#777777"


def _apply_style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.7)


def plot_bias_and_ipw(
    g2_primary: dict,
    g34: dict,
    out_path: str | Path,
) -> Path:
    """Two-panel figure: (A) Recall bias & IPW recovery, (B) 95% CI coverage vs eps."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=130)

    # Panel A: True vs Blocked vs Naive vs IPW (eps=5%, 10%, 20%)
    by_eps = {r["eps"]: r for r in g34["by_eps"]}
    labels = [
        "True\n(all frauds)",
        "Blocked\npool only",
        "Naive\n(approved)",
        "IPW\n(ε = 5%)",
        "IPW\n(ε = 10%)",
        "IPW\n(ε = 20%)",
    ]
    vals = [
        g2_primary["r_true"],
        g2_primary["r_on_blocked"],
        g2_primary["r_naive"],
        by_eps[0.05]["r_ipw_mean"],
        by_eps[0.10]["r_ipw_mean"],
        by_eps[0.20]["r_ipw_mean"],
    ]
    errs = [
        0.0,
        0.0,
        0.0,
        by_eps[0.05]["r_ipw_sd"],
        by_eps[0.10]["r_ipw_sd"],
        by_eps[0.20]["r_ipw_sd"],
    ]
    colors = [C_CHARCOAL, C_GRAY, C_RED, C_BLUE, C_BLUE, C_BLUE]

    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.62, color=colors, alpha=0.88, edgecolor="none")
    ax1.errorbar(
        x[3:],
        vals[3:],
        yerr=errs[3:],
        fmt="none",
        ecolor=C_CHARCOAL,
        elinewidth=1.4,
        capsize=4,
        zorder=4,
    )
    ax1.axhline(
        g2_primary["r_true"],
        color=C_CHARCOAL,
        linestyle="--",
        linewidth=1.1,
        alpha=0.75,
        label=f"True recall = {g2_primary['r_true']:.3f}",
    )

    for idx, (bar, v, e) in enumerate(zip(bars, vals, errs)):
        if idx == 2:
            # Place Naive bar value inside top of bar so the bias gap above stays clean
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v - 0.045,
                f"{v:.3f}",
                ha="center",
                va="top",
                fontsize=8.8,
                color="white",
                fontweight="bold",
            )
            continue
        y_pos = v + e + 0.018
        txt = f"{v:.3f}" if e == 0 else f"{v:.3f}\n(±{e:.3f})"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=C_CHARCOAL,
            fontweight="bold" if idx == 0 else "normal",
        )

    bias_pp = g2_primary["bias_r"] * 100.0
    r_mid = 0.5 * (g2_primary["r_naive"] + g2_primary["r_true"])
    ax1.annotate(
        "",
        xy=(1.76, g2_primary["r_naive"]),
        xytext=(1.76, g2_primary["r_true"]),
        arrowprops={"arrowstyle": "<->", "color": C_RED, "lw": 1.4},
    )
    ax1.text(
        1.83,
        r_mid,
        f"{bias_pp:+.1f} pp",
        ha="left",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=C_RED,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": C_RED, "alpha": 0.95},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0.0, 1.09)
    ax1.set_ylabel("Recall at top 1% alert rate")
    ax1.set_title("A. Selective-label recall bias & IPW recovery (k=3, b=1%)")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)
    _apply_style(ax1)

    # Panel B: 95% CI coverage vs exploration rate
    eps_pct = np.array([r["eps"] * 100.0 for r in g34["by_eps"]])
    cov_fp = np.array([r["cov_design_fpc"] for r in g34["by_eps"]])
    cov_se = np.array([r["cov_design_fpc_mc_se"] for r in g34["by_eps"]])
    cov_all = np.array([r["cov_all_obs_fraud"] for r in g34["by_eps"]])

    ax2.axhline(0.95, color=C_CHARCOAL, linestyle="--", linewidth=1.1, label="Nominal 95% target")
    ax2.axhline(0.90, color=C_GRAY, linestyle=":", linewidth=1.0, label="90% calibration floor")

    ax2.plot(
        eps_pct,
        cov_fp,
        marker="o",
        linewidth=2.0,
        color=C_BLUE,
        label="Design-based FP Bernoulli bootstrap",
    )
    ax2.fill_between(
        eps_pct,
        np.clip(cov_fp - 1.96 * cov_se, 0.0, 1.0),
        np.clip(cov_fp + 1.96 * cov_se, 0.0, 1.0),
        color=C_BLUE,
        alpha=0.16,
    )
    ax2.plot(
        eps_pct,
        cov_all,
        marker="s",
        linewidth=1.8,
        linestyle="--",
        color=C_RED,
        label="Naive all-observed-fraud bootstrap",
    )

    for xp, yf, ya in zip(eps_pct, cov_fp, cov_all):
        ax2.annotate(
            f"{yf:.2f}",
            (xp, yf),
            textcoords="offset points",
            xytext=(0, -14 if yf < ya else 7),
            ha="center",
            fontsize=8.2,
            color=C_BLUE,
        )
        ax2.annotate(
            f"{ya:.2f}",
            (xp, ya),
            textcoords="offset points",
            xytext=(0, 7 if ya >= yf else -14),
            ha="center",
            fontsize=8.2,
            color=C_RED,
        )

    ax2.set_xscale("log")
    ax2.set_xticks(eps_pct)
    ax2.set_xticklabels([f"{int(p)}%" for p in eps_pct])
    ax2.set_ylim(0.55, 1.02)
    ax2.set_xlabel("Exploration rate ε on legacy-blocked transactions (log scale)")
    ax2.set_ylabel("Empirical 95% CI coverage (1,000 trials)")
    ax2.set_title("B. Finite-sample 95% CI calibration")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.3)
    _apply_style(ax2)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cost_tradeoff(
    g5_cost: dict,
    cr_star_by_k: dict[int, float],
    out_path: str | Path,
) -> Path:
    """Two-panel figure: (A) SD(R_IPW) vs daily exploration cost, (B) c_r* across k."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=130)

    rows = g5_cost["by_eps"]
    sd_vals = np.array([r["r_ipw_sd"] for r in rows])
    eps_vals = [r["eps"] for r in rows]
    cha_daily = np.array([r["channel_a_release_daily"] for r in rows])
    chb_1 = np.array([r["channel_b_review_daily"]["c_r=1"] for r in rows])
    chb_5 = np.array([r["channel_b_review_daily"]["c_r=5"] for r in rows])
    chb_25 = np.array([r["channel_b_review_daily"]["c_r=25"] for r in rows])

    ax1.plot(cha_daily, sd_vals, marker="o", linewidth=2.3, color=C_CHARCOAL,
             label="Channel A: Random release (extra fraud loss)")
    ax1.plot(chb_1, sd_vals, marker="^", linewidth=1.8, linestyle="--", color=C_GREEN,
             label="Channel B: Proactive review (c_r = 1)")
    ax1.plot(chb_5, sd_vals, marker="s", linewidth=1.9, linestyle="-.", color=C_BLUE,
             label="Channel B: Proactive review (c_r = 5)")
    ax1.plot(chb_25, sd_vals, marker="D", linewidth=1.8, linestyle=":", color=C_RED,
             label="Channel B: Proactive review (c_r = 25)")

    for x_a, s_v, e_v in zip(cha_daily, sd_vals, eps_vals):
        ax1.annotate(
            f"ε={int(e_v*100)}%",
            (x_a, s_v),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.0,
            color=C_CHARCOAL,
        )

    ax1.axhline(
        g5_cost["target_sd"],
        color=C_AMBER,
        linestyle="--",
        linewidth=1.2,
        label=f"Target precision: SD = {g5_cost['target_sd']:.2f}",
    )
    ax1.set_xscale("log")
    ax1.set_xlim(10, 45000)
    ax1.set_ylim(0.006, 0.0525)
    ax1.set_xlabel("Expected daily exploration cost (amount units / day, log scale)")
    ax1.set_ylabel("Estimator standard deviation SD(R_IPW)")
    ax1.set_title(
        f"A. Precision vs. daily exploration cost (break-even c_r* = {g5_cost['c_r_star']:.2f})"
    )
    ax1.legend(loc="upper right", frameon=True, fontsize=7.6)
    _apply_style(ax1)

    # Panel B: Break-even unit review cost c_r* across legacy policies k
    ks = sorted(cr_star_by_k.keys())
    crs = [cr_star_by_k[k] for k in ks]
    x2 = np.arange(len(ks))
    bars2 = ax2.bar(
        x2,
        crs,
        width=0.55,
        color=[C_BLUE if k == 3 else "#8FBBD9" for k in ks],
        alpha=0.92,
    )
    for bar, v in zip(bars2, crs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.45,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=C_CHARCOAL,
        )

    ax2.axhline(5.0, color=C_GREEN, linestyle="--", linewidth=1.2, label="Baseline review cost c_r = 5 (Review cheaper)")
    ax2.axhline(25.0, color=C_RED, linestyle=":", linewidth=1.3, label="High review cost c_r = 25 (Release cheaper)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"k = {k}\n(Amount + V1..V{k})" for k in ks], fontsize=8.8)
    ax2.set_ylim(0.0, max(max(crs), 25.0) * 1.18)
    ax2.set_ylabel("Break-even review cost c_r* (amount units / review)")
    ax2.set_title("B. Break-even unit review cost c_r* across legacy policies (b=1%)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.3)
    _apply_style(ax2)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_feedback_loop(
    g5_fb: dict,
    out_path: str | Path,
) -> Path:
    """Two-panel figure comparing full-data vs approved-only retrained LightGBM."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    m_full = g5_fb["full_data_model"]
    m_app = g5_fb["approved_only_model"]
    delta = g5_fb["delta_approved_minus_full"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.8, 4.6), dpi=130, gridspec_kw={"width_ratios": [1.55, 1.05]}
    )

    metrics = [
        ("OOF\nPR-AUC", m_full["oof_pr_auc"], m_app["oof_pr_auc"], delta["oof_pr_auc"]),
        (
            "Recall\n(@top 0.15%)",
            m_full["top_0_15pct"]["r_true_overall"],
            m_app["top_0_15pct"]["r_true_overall"],
            delta["top_0_15pct_r_overall"],
        ),
        (
            "Blocked Recall\n(@p ≥ 0.5)",
            m_full["thr_0_5"]["r_on_blocked_frauds"],
            m_app["thr_0_5"]["r_on_blocked_frauds"],
            delta["thr_0_5_r_blocked"],
        ),
        (
            "Overall Recall\n(@top 1.0%)",
            m_full["r_true_overall"],
            m_app["r_true_overall"],
            delta["r_true_overall"],
        ),
    ]

    x = np.arange(len(metrics))
    w = 0.35
    ax1.bar(
        x - w / 2,
        [m[1] for m in metrics],
        width=w,
        color=C_CHARCOAL,
        alpha=0.88,
        label="Trained on full labeled data",
    )
    ax1.bar(
        x + w / 2,
        [m[2] for m in metrics],
        width=w,
        color=C_RED,
        alpha=0.85,
        label="Retrained on approved-only data (no exploration)",
    )

    for i, (_, v_f, v_a, d_v) in enumerate(metrics):
        ax1.text(x[i] - w / 2, v_f + 0.015, f"{v_f:.3f}", ha="center", va="bottom", fontsize=8.3, color=C_CHARCOAL)
        ax1.text(x[i] + w / 2, v_a + 0.015, f"{v_a:.3f}", ha="center", va="bottom", fontsize=8.3, color=C_RED)
        ax1.text(
            x[i],
            max(v_f, v_a) + 0.072,
            f"Δ {d_v*100:+.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=C_RED if d_v < -0.005 else C_GRAY,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=8.7)
    ax1.set_ylim(0.0, 1.15)
    ax1.set_ylabel("Score / Recall")
    ax1.set_title("A. Approved-only retraining hurts PR-AUC & high-precision recall")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.2)
    _apply_style(ax1)

    # Panel B: Financial cost at realistic high-precision operating points
    cost_groups = [
        (
            "Total cost at p ≥ 0.5\n(c_r = 5; FA: 20 → 51)",
            m_full["thr_0_5"]["total_cost"],
            m_app["thr_0_5"]["total_cost"],
            delta["thr_0_5_extra_total_cost"],
        ),
        (
            "Missed fraud loss\n(@top 0.15% alerts)",
            m_full["top_0_15pct"]["missed_fraud_amount"],
            m_app["top_0_15pct"]["missed_fraud_amount"],
            delta["top_0_15pct_extra_missed_amount"],
        ),
    ]
    x2 = np.arange(len(cost_groups))
    w2 = 0.34
    ax2.bar(x2 - w2 / 2, [c[1] for c in cost_groups], width=w2, color=C_CHARCOAL, alpha=0.88, label="Full-data LightGBM")
    ax2.bar(x2 + w2 / 2, [c[2] for c in cost_groups], width=w2, color=C_RED, alpha=0.85, label="Approved-only LightGBM")

    max_y = max(max(c[1], c[2]) for c in cost_groups)
    for i, (_, v_f, v_a, extra) in enumerate(cost_groups):
        pct = 100.0 * extra / max(v_f, 1e-9)
        ax2.text(x2[i] - w2 / 2, v_f + max_y * 0.018, f"{v_f:,.0f}", ha="center", va="bottom", fontsize=8.4, color=C_CHARCOAL)
        ax2.text(x2[i] + w2 / 2, v_a + max_y * 0.018, f"{v_a:,.0f}", ha="center", va="bottom", fontsize=8.4, color=C_RED)
        ax2.text(
            x2[i],
            max(v_f, v_a) + max_y * 0.088,
            f"{extra:+,.0f} ({pct:+.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=C_RED if extra > 0 else C_GREEN,
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[0] for c in cost_groups], fontsize=8.6)
    ax2.set_ylim(0.0, max_y * 1.25)
    ax2.set_ylabel("2-day cost / loss (amount units)")
    ax2.set_title("B. Financial cost of retraining without exploration")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.2)
    _apply_style(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
