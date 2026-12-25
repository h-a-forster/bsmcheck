"""Generate four publication-quality 300 DPI figures from results/audit_summary.json and audit_curves.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"

# Colorblind-safe Okabe-Ito inspired palette
C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_GOLD = "#E69F00"
C_SLATE = "#5C6B73"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CCCCCC",
            "figure.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.15,
        }
    )


def make_fig1(summary: dict, curves: dict) -> None:
    """Audit 1: Pricing LRE & Catastrophic Cancellation Census."""
    a1 = summary["audit_1_pricing"]
    c1 = curves["audit_1"]

    reg_order = [
        ("normal", "Normal"),
        ("deep_wings", "Deep Wings\n(|d1| 5..12)"),
        ("ultra_short_expiry", "Ultra-Short\n(1m..1h)"),
        ("extreme_vol", "Extreme Vol\n(0.5%..500%)"),
        ("low_sigma_sqrt_t", "Low vol*sqrt(T)\n(1e-6..1e-3)"),
        ("signed_rates", "Signed Rates\n(-5%..+15%)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    x = np.arange(len(reg_order))
    width = 0.36

    nv_med = [a1["regimes"][k]["naive_lre"]["median"] for k, _ in reg_order]
    nv_p05 = [a1["regimes"][k]["naive_lre"]["p05"] for k, _ in reg_order]
    st_med = [a1["regimes"][k]["stabilized_lre"]["median"] for k, _ in reg_order]
    st_p05 = [a1["regimes"][k]["stabilized_lre"]["p05"] for k, _ in reg_order]

    ax1.bar(x - width / 2, nv_med, width, color=C_ORANGE, alpha=0.88, label="Naive norm.cdf (median)")
    ax1.bar(x + width / 2, st_med, width, color=C_TEAL, alpha=0.90, label="Stabilized erfc/erfcx (median)")

    # Plot p05 markers as downward whiskers from median to p05
    ax1.errorbar(
        x - width / 2,
        nv_med,
        yerr=[np.maximum(np.array(nv_med) - np.array(nv_p05), 0.0), np.zeros(len(x))],
        fmt="none",
        ecolor="#7A2E00",
        elinewidth=1.4,
        capsize=3.5,
        label="5th percentile tail (p05)",
    )
    ax1.errorbar(
        x + width / 2,
        st_med,
        yerr=[np.maximum(np.array(st_med) - np.array(st_p05), 0.0), np.zeros(len(x))],
        fmt="none",
        ecolor="#004D38",
        elinewidth=1.4,
        capsize=3.5,
    )

    ax1.axhline(6.0, color="#B22222", linestyle=":", linewidth=1.2, label="Severe accuracy loss (<6 digits)")
    ax1.axhline(15.95, color=C_SLATE, linestyle="--", linewidth=0.9, alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in reg_order], fontsize=8.5)
    ax1.set_ylabel("Log Relative Error (Significant Decimal Digits)")
    ax1.set_ylim(0, 17.5)
    ax1.set_title("A. Precision Across Six Stress Regimes (Median & p05)")
    ax1.legend(loc="lower left", fontsize=8.3)

    # Panel B: LRE vs |d1| scatter
    d1_arr = np.asarray(c1["scatter_d1"], dtype=np.float64)
    nv_arr = np.asarray(c1["scatter_naive_lre"], dtype=np.float64)
    st_arr = np.asarray(c1["scatter_stab_lre"], dtype=np.float64)

    ax2.scatter(d1_arr, nv_arr, s=16, alpha=0.55, color=C_ORANGE, edgecolors="none", label="Naive norm.cdf")
    ax2.scatter(d1_arr, st_arr, s=16, alpha=0.65, color=C_TEAL, edgecolors="none", label="Stabilized erfc/erfcx")
    ax2.axvline(8.3, color="#B22222", linestyle="--", linewidth=1.1, alpha=0.8, label="1 - Φ(x) precision cliff (|d1| ≈ 8.3)")
    ax2.set_xlabel("Standardized Distance |d1|")
    ax2.set_ylabel("Log Relative Error (Significant Decimal Digits)")
    ax2.set_xlim(0, 12.8)
    ax2.set_ylim(-0.4, 17.0)
    ax2.set_title("B. Precision vs. |d1| (Deep Wings, Ultra-Short, Low vol*sqrt(T))")
    ax2.legend(loc="lower left", fontsize=8.4)

    fig.suptitle(
        f"Audit 1: Float64 BSM Pricing Accuracy vs. 110-Digit mpmath Oracle ({a1['total_contracts']:,} Contracts)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_pricing_lre_census.png")
    plt.close(fig)


def make_fig2(summary: dict, curves: dict) -> None:
    """Audit 2: Implied Volatility Inversion Shootout (12,000 stress points)."""
    a2 = summary["audit_2_iv"]
    c2 = curves["audit_2"]

    n_s = a2["n_per_stratum"]
    tot_a2 = a2["total_points"]
    strata_labels = [
        f"Normal\n({n_s:,})",
        f"Deep OTM\nWings ({n_s:,})",
        f"Ultra-Short\nExpiry ({n_s:,})",
        f"Extreme Vol\n({n_s:,})",
    ]
    solver_specs = [
        ("newton_naive", "Naive Newton", C_ORANGE),
        ("brentq", "SciPy brentq", C_GOLD),
        ("halley_rational", "Halley (Raw Price)", C_BLUE),
        ("log_halley_branch", "Log-Halley Branch", C_TEAL),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    x = np.arange(len(strata_labels))
    width = 0.20
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    for (sname, slabel, scolor), off in zip(solver_specs, offsets, strict=True):
        vals = c2["solvers"][sname]["failure_pct_by_stratum"]
        bars = ax1.bar(x + off, vals, width, color=scolor, alpha=0.90, label=slabel)
        for bar, v in zip(bars, vals, strict=True):
            if v >= 0.5:
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
            elif v == 0.0:
                ax1.text(bar.get_x() + bar.get_width() / 2, 0.7, "0%", ha="center", va="bottom", fontsize=7.0, color="#333333")

    ax1.set_xticks(x)
    ax1.set_xticklabels(strata_labels)
    ax1.set_ylabel("Convergence Failure Rate (%)")
    max_fail = max(max(c2["solvers"][s]["failure_pct_by_stratum"]) for s, _, _ in solver_specs)
    ax1.set_ylim(0, max(max_fail * 1.18, 12.0))
    ax1.set_title(f"A. Solver Failure Rate by Stress Stratum (N = {tot_a2:,})")
    ax1.legend(loc="upper left", fontsize=8.4)

    # Panel B: Speed (median & p99 us) vs Overall Failure Rate
    y_pos = np.arange(len(solver_specs))
    med_us = [a2["solvers"][s]["latency_us"]["median"] for s, _, _ in solver_specs]
    p99_us = [a2["solvers"][s]["latency_us"]["p99"] for s, _, _ in solver_specs]
    fail_all = [a2["solvers"][s]["failure"]["pct"] for s, _, _ in solver_specs]
    lre_med = [a2["solvers"][s]["lre"]["median"] or 0.0 for s, _, _ in solver_specs]

    bar_h = 0.34
    ax2.barh(y_pos - bar_h / 2, med_us, bar_h, color=[c for _, _, c in solver_specs], alpha=0.92, label="Median latency (µs)")
    ax2.barh(y_pos + bar_h / 2, p99_us, bar_h, color=[c for _, _, c in solver_specs], alpha=0.40, hatch="//", edgecolor="#333333", linewidth=0.5, label="p99 latency (µs)")

    max_lat = max(p99_us)
    for idx, (m, p99, fl, lre) in enumerate(zip(med_us, p99_us, fail_all, lre_med, strict=True)):
        ax2.text(
            p99 * 1.18,
            idx,
            f"med {m:.1f} µs | p99 {p99:.1f} µs\nfail {fl:.2f}% | LRE {lre:.1f}",
            va="center",
            ha="left",
            fontsize=8.0,
        )

    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl, _ in solver_specs])
    ax2.invert_yaxis()
    ax2.set_xlabel("Latency per Inversion (µs, log scale; lower is faster)")
    ax2.set_xlim(10.0, max_lat * 55.0)
    ax2.set_title(f"B. Latency Profile & Overall Accuracy (All {tot_a2:,} Points)")
    ax2.legend(loc="lower right", fontsize=8.4)

    fig.suptitle(
        f"Audit 2: Implied Volatility Inversion Shootout Across {tot_a2:,} Stress Points",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_iv_inversion_shootout.png")
    plt.close(fig)


def make_fig3(summary: dict, curves: dict) -> None:
    """Audit 3: Bump-and-Reprice FD vs Analytical vs Complex-Step Greeks V-Curves."""
    c3 = curves["audit_3"]
    h = np.asarray(c3["h_grid"], dtype=np.float64)

    panels = [
        ("near_expiry_atm_pin", "gamma", f"A. Gamma — {c3['scenarios']['near_expiry_atm_pin']['label']}", True),
        ("near_expiry_atm_pin", "vanna", f"B. Vanna — {c3['scenarios']['near_expiry_atm_pin']['label']}", False),
        ("deep_otm_wing", "volga", f"C. Volga — {c3['scenarios']['deep_otm_wing']['label']}", False),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7), sharey=True)

    for ax, (sc_key, greek, title, show_price_cs) in zip(axes, panels, strict=True):
        sc = c3["scenarios"][sc_key]
        fd_err = np.clip(sc["fd_curves"][greek], 1e-16, 1e3)
        cs_err = np.clip(sc["cs_curves"][greek], 1e-16, 1e3)
        ana_raw = sc["analytical_err"][greek]
        ana_plot = max(ana_raw, 1e-16)

        ax.loglog(h, fd_err, color=C_ORANGE, linewidth=2.1, marker="o", markersize=3.2, label="Central FD (bump-and-reprice)")
        if show_price_cs:
            pcs_err = np.clip(sc["gamma_price_cs_curve"], 1e-16, 1e3)
            ax.loglog(
                h,
                pcs_err,
                color=C_PURPLE,
                linewidth=1.7,
                linestyle="-.",
                label="Price-only 2nd-order CS (cancels!)",
            )
        ax.loglog(h, cs_err, color=C_TEAL, linewidth=2.1, linestyle="-", marker="s", markersize=2.8, label="Complex-step (cancellation-free)")
        ax.axhline(ana_plot, color=C_NAVY, linestyle="--", linewidth=1.4, label=f"Analytical float64 ({ana_raw:.1e})")

        # Mark optimal FD step h*
        best_i = int(np.argmin(fd_err))
        ax.scatter([h[best_i]], [fd_err[best_i]], color="#B22222", s=45, zorder=5)
        ax.annotate(
            f"FD best\nh={h[best_i]:.0e}\nerr={fd_err[best_i]:.1e}",
            xy=(h[best_i], fd_err[best_i]),
            xytext=(h[best_i] * 8.0, min(fd_err[best_i] * 80.0, 1e-2)),
            fontsize=7.6,
            arrowprops={"arrowstyle": "->", "color": "#B22222", "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#B22222", "alpha": 0.85},
        )

        ax.set_xlabel("Relative Bump Size h")
        ax.set_title(title)
        ax.set_xlim(h[0] * 0.7, h[-1] * 1.4)
        ax.set_ylim(5e-17, 5e1)
        ax.legend(loc="lower right", fontsize=7.6)

    axes[0].set_ylabel("Relative Error vs. 130-Digit mpmath Oracle")
    fig.suptitle("Audit 3: Truncation vs. Cancellation V-Curves — FD vs. Complex-Step vs. Analytical Greeks", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_greeks_bump_vcurves.png")
    plt.close(fig)


def make_fig4(summary: dict, curves: dict) -> None:
    """Audit 4: American Option Pricing Accuracy & Speed-Accuracy Pareto Frontier."""
    a4 = summary["audit_4_american"]
    c4 = curves["audit_4"]

    method_specs = [
        ("BAW_1987", "BAW (1987)", C_ORANGE),
        ("BS_2002", "Bjerksund-\nStensland (2002)", C_GOLD),
        ("CRR_100", "CRR\n(N=100)", C_PURPLE),
        ("CRR_500", "CRR\n(N=500)", C_SLATE),
        ("LR_101", "Leisen-Reimer\n(N=101)", C_BLUE),
        ("LR_501", "Leisen-Reimer\n(N=501)", C_TEAL),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Signed error boxplot (bps of K)
    data = [c4["methods"][m]["signed_bps"] for m, _, _ in method_specs]
    positions = np.arange(len(method_specs))
    bp = ax1.boxplot(
        data,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 3.5, "alpha": 0.45, "markerfacecolor": "#555555", "markeredgecolor": "none"},
        medianprops={"color": "#111111", "linewidth": 1.6},
        whiskerprops={"linewidth": 1.1},
        capprops={"linewidth": 1.1},
    )
    for patch, (_, _, col) in zip(bp["boxes"], method_specs, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    # Overlay mean bias markers
    means = [a4["methods"][m]["mean_bias_bps"] for m, _, _ in method_specs]
    ax1.scatter(positions, means, marker="D", s=34, color="#B22222", zorder=5, label="Mean signed bias")
    ax1.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.set_xticks(positions)
    ax1.set_xticklabels([lbl for _, lbl, _ in method_specs], fontsize=8.4)
    ax1.set_ylabel("Signed Pricing Error (bps of Strike K)")
    tot_a4 = a4["total_contracts"]
    ax1.set_title(f"A. Signed Error Distribution Across {tot_a4:,} American Contracts")
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Speed-Accuracy Pareto Frontier (log-log)
    pareto_pts = {p["method"]: p for p in c4["pareto_points"]}
    short_names = {
        "BAW_1987": "BAW (1987)",
        "BS_2002": "BS (2002)",
        "CRR_100": "CRR-100",
        "CRR_500": "CRR-500",
        "LR_101": "LR-101",
        "LR_501": "LR-501",
    }
    offsets = {
        "BAW_1987": (10, 6),
        "BS_2002": (10, 6),
        "CRR_100": (-118, -18),
        "LR_101": (12, 8),
        "CRR_500": (-124, -14),
        "LR_501": (12, 10),
    }

    # Compute true non-dominated Pareto frontier (minimize median_us AND mae_bps)
    pts_sorted = sorted(c4["pareto_points"], key=lambda p: p["median_us"])
    frontier = []
    best_mae = float("inf")
    for p in pts_sorted:
        if p["mae_bps"] < best_mae:
            frontier.append(p)
            best_mae = p["mae_bps"]
    frontier_names = {p["method"] for p in frontier}

    for m, _, col in method_specs:
        pt = pareto_pts[m]
        ax2.scatter(pt["median_us"], pt["mae_bps"], s=95, color=col, edgecolor="#111111", linewidth=0.9, zorder=5)
        dx, dy = offsets[m]
        ax2.annotate(
            f"{short_names[m]}\n({pt['median_us']:.0f} µs, {pt['mae_bps']:.2f} bp)",
            xy=(pt["median_us"], pt["mae_bps"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if m in frontier_names else "normal",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7} if m in ("CRR_100", "LR_101", "CRR_500", "LR_501") else None,
        )

    ax2.plot(
        [p["median_us"] for p in frontier],
        [p["mae_bps"] for p in frontier],
        color=C_NAVY,
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        label="Pareto-optimal frontier",
        zorder=3,
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Median Pricing Latency per Contract (µs, log scale)")
    ax2.set_ylabel("Mean Absolute Error vs. Richardson LR-2001/4001 (bps, log scale)")
    ax2.set_title(f"B. Speed–Accuracy Pareto Frontier ({tot_a4:,} Contracts)")
    ax2.set_xlim(min(p["median_us"] for p in pts_sorted) * 0.55, max(p["median_us"] for p in pts_sorted) * 6.5)
    ax2.set_ylim(min(p["mae_bps"] for p in pts_sorted) * 0.45, max(p["mae_bps"] for p in pts_sorted) * 2.2)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Audit 4: American Option Approximation Accuracy vs. Richardson Leisen-Reimer Benchmark", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_american_pareto.png")
    plt.close(fig)


def main() -> None:
    _apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    summary = json.loads((RESULTS_DIR / "audit_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((RESULTS_DIR / "audit_curves.json").read_text(encoding="utf-8"))

    make_fig1(summary, curves)
    make_fig2(summary, curves)
    make_fig3(summary, curves)
    make_fig4(summary, curves)
    print(f"Generated 4 figures in {FIG_DIR.name}/")


if __name__ == "__main__":
    main()
