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

    # Build exact formatted tokens directly from audit_summary.json
    report_checks: list[tuple[str, str]] = [
        # Audit 1 overall & regimes
        ("A1 total contracts", f"{a1['total_contracts']:,}"),
        ("A1 overall naive med LRE", f"{a1['overall']['naive_lre']['median']:.2f}"),
        ("A1 overall naive p05 LRE", f"{a1['overall']['naive_lre']['p05']:.2f}"),
        ("A1 overall naive min LRE", f"{a1['overall']['naive_lre']['min']:.2f}"),
        ("A1 overall stab med LRE", f"{a1['overall']['stabilized_lre']['median']:.2f}"),
        ("A1 overall stab p05 LRE", f"{a1['overall']['stabilized_lre']['p05']:.2f}"),
        ("A1 overall stab min LRE", f"{a1['overall']['stabilized_lre']['min']:.2f}"),
        ("A1 low_s naive med LRE", f"{a1['regimes']['low_sigma_sqrt_t']['naive_lre']['median']:.2f}"),
        ("A1 low_s naive med ULP", f"{a1['regimes']['low_sigma_sqrt_t']['naive_ulp_median']:,.1f}"),
        ("A1 low_s stab med LRE", f"{a1['regimes']['low_sigma_sqrt_t']['stabilized_lre']['median']:.2f}"),
        ("A1 low_s stab med ULP", f"{a1['regimes']['low_sigma_sqrt_t']['stabilized_ulp_median']:.1f}"),
        ("A1 ultra_short naive med ULP", f"{a1['regimes']['ultra_short_expiry']['naive_ulp_median']:.1f}"),
        ("A1 black76 stab med LRE", f"{a1['black76_check']['stabilized_lre']['median']:.2f}"),
        # Audit 2 solvers
        ("A2 total points", f"{a2['total_points']:,}"),
        ("A2 newton fail pct", f"{a2['solvers']['newton_naive']['failure']['pct']:.2f}%"),
        ("A2 newton fail k", f"{a2['solvers']['newton_naive']['failure']['k']:,}"),
        ("A2 newton deep wing fail pct", f"{a2['solvers']['newton_naive']['per_stratum']['deep_otm_wings']['failure']['pct']:.2f}%"),
        ("A2 newton ultra short fail pct", f"{a2['solvers']['newton_naive']['per_stratum']['ultra_short_expiry']['failure']['pct']:.2f}%"),
        ("A2 newton extreme vol fail pct", f"{a2['solvers']['newton_naive']['per_stratum']['extreme_vol']['failure']['pct']:.2f}%"),
        ("A2 newton normal fail pct", f"{a2['solvers']['newton_naive']['per_stratum']['normal']['failure']['pct']:.2f}%"),
        ("A2 newton med us", f"{a2['solvers']['newton_naive']['latency_us']['median']:.1f}"),
        ("A2 newton p99 us", f"{a2['solvers']['newton_naive']['latency_us']['p99']:,.1f}"),
        ("A2 brentq fail pct", f"{a2['solvers']['brentq']['failure']['pct']:.2f}%"),
        ("A2 brentq med us", f"{a2['solvers']['brentq']['latency_us']['median']:.1f}"),
        ("A2 brentq p99 us", f"{a2['solvers']['brentq']['latency_us']['p99']:.1f}"),
        ("A2 halley med us", f"{a2['solvers']['halley_rational']['latency_us']['median']:.1f}"),
        ("A2 log_halley fail pct", f"{a2['solvers']['log_halley_branch']['failure']['pct']:.2f}%"),
        ("A2 log_halley med LRE", f"{a2['solvers']['log_halley_branch']['lre']['median']:.2f}"),
        ("A2 log_halley p05 LRE", f"{a2['solvers']['log_halley_branch']['lre']['p05']:.2f}"),
        ("A2 log_halley med us", f"{a2['solvers']['log_halley_branch']['latency_us']['median']:.1f}"),
        ("A2 log_halley p99 us", f"{a2['solvers']['log_halley_branch']['latency_us']['p99']:.1f}"),
        ("A2 oracle check med LRE", f"{a2['oracle_iv_verification']['log_halley_vs_oracle_lre']['median']:.2f}"),
        ("A2 oracle check min LRE", f"{a2['oracle_iv_verification']['log_halley_vs_oracle_lre']['min']:.2f}"),
        # Audit 3 Greeks
        ("A3 pin gamma ana", f"{a3['scenarios']['near_expiry_atm_pin']['greeks']['gamma']['analytical_rel_err']:.2e}"),
        ("A3 pin gamma fd best", f"{a3['scenarios']['near_expiry_atm_pin']['greeks']['gamma']['fd_min_rel_err']:.2e}"),
        ("A3 pin vanna fd best", f"{a3['scenarios']['near_expiry_atm_pin']['greeks']['vanna']['fd_min_rel_err']:.2e}"),
        ("A3 pin vanna cs@1e-11", f"{a3['scenarios']['near_expiry_atm_pin']['greeks']['vanna']['cs_err_at_1e-11']:.2e}"),
        ("A3 pin volga fd best", f"{a3['scenarios']['near_expiry_atm_pin']['greeks']['volga']['fd_min_rel_err']:.2e}"),
        ("A3 pin volga fd@1e-11", f"{a3['scenarios']['near_expiry_atm_pin']['greeks']['volga']['fd_err_at_1e-11']:.2e}"),
        ("A3 pin volga cs@1e-11", f"{a3['scenarios']['near_expiry_atm_pin']['greeks']['volga']['cs_err_at_1e-11']:.2e}"),
        ("A3 wing volga fd best", f"{a3['scenarios']['deep_otm_wing']['greeks']['volga']['fd_min_rel_err']:.2e}"),
        ("A3 wing volga cs@1e-11", f"{a3['scenarios']['deep_otm_wing']['greeks']['volga']['cs_err_at_1e-11']:.2e}"),
        # Audit 4 American
        ("A4 total contracts", f"{a4['total_contracts']}"),
        ("A4 ref med uncert", f"{a4['reference_uncertainty_bps']['median']:.3f}"),
        ("A4 BAW bias", f"{a4['methods']['BAW_1987']['mean_bias_bps']:+.2f}"),
        ("A4 BAW MAE", f"{a4['methods']['BAW_1987']['mae_bps']:.2f}"),
        ("A4 BAW RMSE", f"{a4['methods']['BAW_1987']['rmse_bps']:.2f}"),
        ("A4 BAW max", f"{a4['methods']['BAW_1987']['max_abs_bps']:.2f}"),
        ("A4 BAW >5bp", f"{a4['methods']['BAW_1987']['err_gt_5bps']['pct']:.1f}%"),
        ("A4 BAW med us", f"{a4['methods']['BAW_1987']['latency_us']['median']:.1f}"),
        ("A4 BS2002 bias", f"{a4['methods']['BS_2002']['mean_bias_bps']:+.2f}"),
        ("A4 BS2002 MAE", f"{a4['methods']['BS_2002']['mae_bps']:.2f}"),
        ("A4 BS2002 max", f"{a4['methods']['BS_2002']['max_abs_bps']:.2f}"),
        ("A4 BS2002 med us", f"{a4['methods']['BS_2002']['latency_us']['median']:.1f}"),
        ("A4 CRR100 MAE", f"{a4['methods']['CRR_100']['mae_bps']:.2f}"),
        ("A4 LR101 MAE", f"{a4['methods']['LR_101']['mae_bps']:.2f}"),
        ("A4 CRR500 MAE", f"{a4['methods']['CRR_500']['mae_bps']:.2f}"),
        ("A4 LR501 MAE", f"{a4['methods']['LR_501']['mae_bps']:.2f}"),
    ]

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
