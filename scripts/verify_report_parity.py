"""Programmatic parity verifier ensuring REPORT.md and README.md match results/audit_summary.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "results" / "audit_summary.json"
REPORT_PATH = ROOT / "REPORT.md"
README_PATH = ROOT / "README.md"


def _check_tokens(doc_name: str, text: str, expected_tokens: list[tuple[str, str]]) -> list[str]:
    failures: list[str] = []
    for label, token in expected_tokens:
        if token not in text:
            failures.append(f"[{doc_name}] Missing {label}: expected exact token {token!r}")
    return failures


def main() -> int:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    readme_text = README_PATH.read_text(encoding="utf-8")

    a1 = summary["audit_1_pricing"]
    a2 = summary["audit_2_iv"]
    a3 = summary["audit_3_greeks"]
    a4 = summary["audit_4_american"]

    # Build exact formatted tokens directly from audit_summary.json (every table cell & headline)
    report_checks: list[tuple[str, str]] = [
        # Audit 1 overall & Black-76
        ("A1 total contracts", f"{a1['total_contracts']:,}"),
        ("A1 overall naive med LRE", f"{a1['overall']['naive_lre']['median']:.2f}"),
        ("A1 overall naive p05 LRE", f"{a1['overall']['naive_lre']['p05']:.2f}"),
        ("A1 overall naive min LRE", f"{a1['overall']['naive_lre']['min']:.2f}"),
        ("A1 overall stab med LRE", f"{a1['overall']['stabilized_lre']['median']:.2f}"),
        ("A1 overall stab p05 LRE", f"{a1['overall']['stabilized_lre']['p05']:.2f}"),
        ("A1 overall stab min LRE", f"{a1['overall']['stabilized_lre']['min']:.2f}"),
        ("A1 black76 naive med LRE", f"{a1['black76_check']['naive_lre']['median']:.2f}"),
        ("A1 black76 naive min LRE", f"{a1['black76_check']['naive_lre']['min']:.2f}"),
        ("A1 black76 stab med LRE", f"{a1['black76_check']['stabilized_lre']['median']:.2f}"),
        ("A1 black76 stab min LRE", f"{a1['black76_check']['stabilized_lre']['min']:.2f}"),
    ]

    # Audit 1: all 6 per-regime rows (every LRE and ULP cell)
    for reg_key in (
        "normal",
        "deep_wings",
        "ultra_short_expiry",
        "extreme_vol",
        "low_sigma_sqrt_t",
        "signed_rates",
    ):
        reg = a1["regimes"][reg_key]
        report_checks.extend(
            [
                (f"A1 {reg_key} naive med LRE", f"{reg['naive_lre']['median']:.2f}"),
                (f"A1 {reg_key} naive p05 LRE", f"{reg['naive_lre']['p05']:.2f}"),
                (f"A1 {reg_key} naive min LRE", f"{reg['naive_lre']['min']:.2f}"),
                (f"A1 {reg_key} naive med ULP", f"{reg['naive_ulp_median']:,.1f}"),
                (f"A1 {reg_key} stab med LRE", f"{reg['stabilized_lre']['median']:.2f}"),
                (f"A1 {reg_key} stab p05 LRE", f"{reg['stabilized_lre']['p05']:.2f}"),
                (f"A1 {reg_key} stab min LRE", f"{reg['stabilized_lre']['min']:.2f}"),
                (f"A1 {reg_key} stab med ULP", f"{reg['stabilized_ulp_median']:,.1f}"),
            ]
        )

    # Audit 2: overall solvers, CIs, failure reasons, per-stratum breakdown, and oracle IV check
    report_checks.extend(
        [
            ("A2 total points", f"{a2['total_points']:,}"),
            ("A2 oracle check med LRE", f"{a2['oracle_iv_verification']['log_halley_vs_oracle_lre']['median']:.2f}"),
            ("A2 oracle check min LRE", f"{a2['oracle_iv_verification']['log_halley_vs_oracle_lre']['min']:.2f}"),
        ]
    )
    for s_key in ("newton_naive", "brentq", "halley_rational", "log_halley_branch"):
        sv = a2["solvers"][s_key]
        fl = sv["failure"]
        report_checks.extend(
            [
                (f"A2 {s_key} fail pct", f"{fl['pct']:.2f}%"),
                (f"A2 {s_key} fail CI", f"[{fl['ci95_low_pct']:.2f}%, {fl['ci95_high_pct']:.2f}%]"),
                (f"A2 {s_key} fail k", f"{fl['k']:,}"),
                (f"A2 {s_key} med LRE", f"{sv['lre']['median']:.2f}"),
                (f"A2 {s_key} p05 LRE", f"{sv['lre']['p05']:.2f}"),
                (f"A2 {s_key} max rel res", f"{sv['max_rel_price_residual']:.2e}"),
                (f"A2 {s_key} med us", f"{sv['latency_us']['median']:,.1f}"),
                (f"A2 {s_key} p99 us", f"{sv['latency_us']['p99']:,.1f}"),
            ]
        )
    for st_key in ("normal", "deep_otm_wings", "ultra_short_expiry", "extreme_vol"):
        nw_st = a2["solvers"]["newton_naive"]["per_stratum"][st_key]
        br_st = a2["solvers"]["brentq"]["per_stratum"][st_key]
        hr_st = a2["solvers"]["halley_rational"]["per_stratum"][st_key]
        lh_st = a2["solvers"]["log_halley_branch"]["per_stratum"][st_key]
        report_checks.extend(
            [
                (f"A2 {st_key} newton fail", f"{nw_st['failure']['pct']:.2f}%"),
                (f"A2 {st_key} brentq med us", f"{br_st['latency_us']['median']:.1f}"),
                (f"A2 {st_key} halley med us", f"{hr_st['latency_us']['median']:.1f}"),
                (f"A2 {st_key} log_halley med us", f"{lh_st['latency_us']['median']:.1f}"),
            ]
        )

    # Audit 3: EVERY row (all 3 scenarios x 3 tracked 2nd-order Greeks = 9 rows x 6 metrics) + price-only CS pitfall
    for sc_key in ("normal", "near_expiry_atm_pin", "deep_otm_wing"):
        report_checks.append(
            (
                f"A3 {sc_key} gamma_price_cs@1e-11",
                f"{a3['scenarios'][sc_key]['gamma_price_cs_err_at_1e-11']:.2f}",
            )
        )
        for g_key in ("gamma", "vanna", "volga"):
            g = a3["scenarios"][sc_key]["greeks"][g_key]
            report_checks.extend(
                [
                    (f"A3 {sc_key} {g_key} ana", f"{g['analytical_rel_err']:.2e}"),
                    (f"A3 {sc_key} {g_key} fd best", f"{g['fd_min_rel_err']:.2e}"),
                    (f"A3 {sc_key} {g_key} fd@1e-4", f"{g['fd_err_at_1e-4']:.2e}"),
                    (f"A3 {sc_key} {g_key} fd@1e-8", f"{g['fd_err_at_1e-8']:.2e}"),
                    (f"A3 {sc_key} {g_key} fd@1e-11", f"{g['fd_err_at_1e-11']:.2e}"),
                    (f"A3 {sc_key} {g_key} cs@1e-11", f"{g['cs_err_at_1e-11']:.2e}"),
                ]
            )

    # Audit 4: overall methods, CIs, latencies, and all 6 per-subregime MAE cells
    report_checks.extend(
        [
            ("A4 total contracts", f"{a4['total_contracts']}"),
            ("A4 ref med uncert", f"{a4['reference_uncertainty_bps']['median']:.3f}"),
            ("A4 ref p95 uncert", f"{a4['reference_uncertainty_bps']['p95']:.2f}"),
            ("A4 ref max uncert", f"{a4['reference_uncertainty_bps']['max']:.2f}"),
        ]
    )
    for m_key in ("BAW_1987", "BS_2002", "CRR_100", "LR_101", "CRR_500", "LR_501"):
        m = a4["methods"][m_key]
        gt5 = m["err_gt_5bps"]
        gt10 = m["err_gt_10bps"]
        report_checks.extend(
            [
                (f"A4 {m_key} bias", f"{m['mean_bias_bps']:+.2f}"),
                (f"A4 {m_key} MAE", f"{m['mae_bps']:.2f}"),
                (f"A4 {m_key} RMSE", f"{m['rmse_bps']:.2f}"),
                (f"A4 {m_key} p95", f"{m['p95_abs_bps']:.2f}"),
                (f"A4 {m_key} max", f"{m['max_abs_bps']:.2f}"),
                (f"A4 {m_key} >5bp CI", f"[{gt5['ci95_low_pct']:.1f}%, {gt5['ci95_high_pct']:.1f}%]"),
                (f"A4 {m_key} >10bp CI", f"[{gt10['ci95_low_pct']:.1f}%, {gt10['ci95_high_pct']:.1f}%]"),
                (f"A4 {m_key} med us", f"{m['latency_us']['median']:,.1f}"),
            ]
        )
        for sub_key in (
            "put_standard_deep_itm",
            "put_long_dated_high_r",
            "put_near_boundary",
            "call_standard_div",
            "call_long_dated_high_q",
            "call_near_boundary",
        ):
            report_checks.append(
                (f"A4 {m_key} {sub_key} MAE", f"{m['per_subregime'][sub_key]['mae_bps']:.2f}")
            )

    readme_checks: list[tuple[str, str]] = [
        ("README plain-English header", "## In plain English"),
        ("README collapsible glossary", "<details>\n<summary>Key terms (plain English)</summary>"),
        ("README A1 low_s naive med ULP", f"{a1['regimes']['low_sigma_sqrt_t']['naive_ulp_median']:,.1f}"),
        ("README A1 low_s stab med ULP", f"{a1['regimes']['low_sigma_sqrt_t']['stabilized_ulp_median']:.1f}"),
        ("README A1 low_s naive med LRE", f"{a1['regimes']['low_sigma_sqrt_t']['naive_lre']['median']:.2f}"),
        ("README A1 low_s stab med LRE", f"{a1['regimes']['low_sigma_sqrt_t']['stabilized_lre']['median']:.2f}"),
        ("README A2 newton fail pct", f"{a2['solvers']['newton_naive']['failure']['pct']:.2f}%"),
        ("README A2 log_halley fail pct", f"{a2['solvers']['log_halley_branch']['failure']['pct']:.2f}%"),
        ("README A2 log_halley med LRE", f"{a2['solvers']['log_halley_branch']['lre']['median']:.2f}"),
        ("README A2 log_halley med us", f"{a2['solvers']['log_halley_branch']['latency_us']['median']:.1f}"),
        ("README A2 log_halley p99 us", f"{a2['solvers']['log_halley_branch']['latency_us']['p99']:.1f}"),
        ("README A4 BAW MAE", f"{a4['methods']['BAW_1987']['mae_bps']:.2f}"),
        ("README A4 BAW max", f"{a4['methods']['BAW_1987']['max_abs_bps']:.2f}"),
        ("README A4 BS2002 MAE", f"{a4['methods']['BS_2002']['mae_bps']:.2f}"),
        ("README A4 CRR500 MAE", f"{a4['methods']['CRR_500']['mae_bps']:.2f}"),
        ("README A4 LR501 MAE", f"{a4['methods']['LR_501']['mae_bps']:.2f}"),
    ]

    errors = []
    errors.extend(_check_tokens("REPORT.md", report_text, report_checks))
    errors.extend(_check_tokens("README.md", readme_text, readme_checks))

    # Verify ordering in README: plain-English intro + collapsible glossary appear BEFORE Technical Overview
    idx_plain = readme_text.find("## In plain English")
    idx_glossary = readme_text.find("<summary>Key terms (plain English)</summary>")
    idx_tech = readme_text.find("## Technical Overview")
    if not (0 <= idx_plain < idx_glossary < idx_tech):
        errors.append("[README.md] Plain-English intro and collapsible glossary must precede Technical Overview.")

    # Verify all 4 figures exist and are non-empty
    fig_dir = ROOT / "results" / "figures"
    for fname in (
        "fig1_pricing_lre_census.png",
        "fig2_iv_inversion_shootout.png",
        "fig3_greeks_bump_vcurves.png",
        "fig4_american_pareto.png",
    ):
        fpath = fig_dir / fname
        if not fpath.exists() or fpath.stat().st_size < 10_000:
            errors.append(f"[figures] Missing or invalid figure: {fname}")

    if errors:
        print(f"PARITY CHECK FAILED ({len(errors)} mismatches):")
        for e in errors:
            print(f"  - {e}")
        return 1

    total_checks = len(report_checks) + len(readme_checks) + 5
    print(f"PARITY CHECK PASSED: {total_checks} / {total_checks} checks verified with 0 mismatches.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
