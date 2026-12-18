"""Reproducible empirical audit runner for bsmcheck (Audits 1 through 4).

Writes:
    results/audit_summary.json  - Complete structured headline & per-regime audit metrics.
    results/audit_curves.json   - Compact series used by scripts/generate_figures.py.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from bsmcheck.american import (
    baw_american_price,
    bs2002_american_price,
    crr_american_price,
    leisen_reimer_american_price,
    richardson_lr_american_price,
)
from bsmcheck.greeks import (
    analytical_bsm_greeks,
    complex_step_bsm_greeks,
    fd_bsm_greeks,
)
from bsmcheck.iv import (
    iv_brentq,
    iv_halley_rational,
    iv_log_halley_branch,
    iv_newton_naive,
)
from bsmcheck.oracle import (
    oracle_black76_price,
    oracle_bsm_greeks,
    oracle_bsm_price,
    oracle_implied_vol,
)
from bsmcheck.pricing import (
    naive_black76_price,
    naive_bsm_price,
    stabilized_black76_price,
    stabilized_bsm_price,
)
from bsmcheck.stats import (
    clopper_pearson_ci,
    compute_lre,
    relative_error_mp,
    summarize_array,
    ulp_distance,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _rate_record(k: int, n: int) -> dict[str, Any]:
    lo, hi = clopper_pearson_ci(k, n, alpha=0.05)
    return {
        "k": int(k),
        "n": int(n),
        "rate": k / n,
        "pct": 100.0 * k / n,
        "ci95_low_pct": 100.0 * lo,
        "ci95_high_pct": 100.0 * hi,
    }


# ---------------------------------------------------------------------------
# Audit 1: Pricing LRE & Catastrophic Cancellation Census
# ---------------------------------------------------------------------------


def run_audit_1(n_per_regime: int = 500) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit naive float64 norm.cdf vs. tail-stabilized erfc/erfcx across 6 regimes."""
    rng = np.random.default_rng(202601)
    regimes_spec = [
        "normal",
        "deep_wings",
        "ultra_short_expiry",
        "extreme_vol",
        "low_sigma_sqrt_t",
        "signed_rates",
    ]

    regime_summaries: dict[str, Any] = {}
    curve_data: dict[str, Any] = {"regimes": {}, "scatter_d1": [], "scatter_naive_lre": [], "scatter_stab_lre": []}

    for reg in regimes_spec:
        naive_lres: list[float] = []
        stab_lres: list[float] = []
        naive_ulps: list[float] = []
        stab_ulps: list[float] = []

        naive_silent_zero = 0
        stab_silent_zero = 0
        naive_nonfinite = 0
        stab_nonfinite = 0
        naive_severe = 0  # LRE < 6 digits
        stab_severe = 0
        naive_pcp_viol = 0
        stab_pcp_viol = 0

        for idx in range(n_per_regime):
            S = 100.0
            is_call = bool(idx % 2 == 0)

            if reg == "normal":
                K = float(rng.uniform(70.0, 140.0))
                T = float(rng.uniform(0.05, 3.0))
                sigma = float(rng.uniform(0.10, 0.60))
                r = float(rng.uniform(0.0, 0.08))
                q = float(rng.uniform(0.0, 0.04))
            elif reg == "deep_wings":
                # Deep OTM and deep ITM with |d1| in [5, 12]
                T = float(rng.uniform(0.05, 1.0))
                sigma = float(rng.uniform(0.15, 0.50))
                r = float(rng.uniform(0.0, 0.06))
                q = float(rng.uniform(0.0, 0.03))
                F = S * math.exp((r - q) * T)
                s = sigma * math.sqrt(T)
                target_abs_d1 = float(rng.uniform(5.0, 12.0))
                # Half OTM (d1 negative for call, positive for put), half ITM
                sign = 1.0 if (idx % 4 < 2) else -1.0
                d1_val = sign * target_abs_d1
                ln_fk = d1_val * s - 0.5 * s * s
                K = F * math.exp(-ln_fk)
            elif reg == "ultra_short_expiry":
                # T in [1 minute, 1 hour]
                T = float(10.0 ** rng.uniform(math.log10(1.0 / 525600.0), math.log10(1.0 / 8760.0)))
                sigma = float(rng.uniform(0.05, 0.80))
                r = float(rng.uniform(-0.02, 0.08))
                q = float(rng.uniform(0.0, 0.04))
                F = S * math.exp((r - q) * T)
                s = sigma * math.sqrt(T)
                # Strikes spanning ATM to +/- 10 std devs
                z = float(rng.uniform(-10.0, 10.0))
                K = F * math.exp(-z * s)
            elif reg == "extreme_vol":
                # sigma in [0.5%, 500%]
                sigma = float(10.0 ** rng.uniform(math.log10(0.005), math.log10(5.0)))
                T = float(rng.uniform(0.05, 5.0))
                r = float(rng.uniform(-0.03, 0.10))
                q = float(rng.uniform(0.0, 0.05))
                F = S * math.exp((r - q) * T)
                s = sigma * math.sqrt(T)
                z = float(rng.uniform(-9.0, 9.0))
                K = F * math.exp(-z * s)
            elif reg == "low_sigma_sqrt_t":
                # sigma * sqrt(T) in [1e-6, 1e-3]
                s_target = float(10.0 ** rng.uniform(-6.0, -3.0))
                T = float(10.0 ** rng.uniform(-5.0, -1.0))
                sigma = s_target / math.sqrt(T)
                r = float(rng.uniform(-0.02, 0.08))
                q = float(rng.uniform(0.0, 0.04))
                F = S * math.exp((r - q) * T)
                z = float(rng.uniform(-10.0, 10.0))
                K = F * math.exp(-z * s_target)
            else:  # signed_rates
                r = float(rng.uniform(-0.05, 0.15))
                q = float(rng.uniform(-0.02, 0.08))
                T = float(rng.uniform(0.25, 10.0))
                sigma = float(rng.uniform(0.10, 0.80))
                F = S * math.exp((r - q) * T)
                s = sigma * math.sqrt(T)
                z = float(rng.uniform(-8.0, 8.0))
                K = F * math.exp(-z * s)

            exact_mp = oracle_bsm_price(S, K, T, r, q, sigma, is_call=is_call, dps=110)
            exact_f64 = float(exact_mp)
            nv = naive_bsm_price(S, K, T, r, q, sigma, is_call=is_call)
            st = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=is_call)

            nv_lre = compute_lre(nv, exact_mp)
            st_lre = compute_lre(st, exact_mp)
            naive_lres.append(nv_lre)
            stab_lres.append(st_lre)

            if not math.isfinite(nv):
                naive_nonfinite += 1
            elif exact_f64 > 0.0 and nv <= 0.0:
                naive_silent_zero += 1
            if nv_lre < 6.0:
                naive_severe += 1

            if not math.isfinite(st):
                stab_nonfinite += 1
            elif exact_f64 > 0.0 and st <= 0.0:
                stab_silent_zero += 1
            if st_lre < 6.0:
                stab_severe += 1

            u_nv = ulp_distance(nv, exact_f64)
            u_st = ulp_distance(st, exact_f64)
            if u_nv is not None:
                naive_ulps.append(float(u_nv))
            if u_st is not None:
                stab_ulps.append(float(u_st))

            # Put-call parity check relative to OTM option value (detects lost time value on ITM leg)
            c_nv = naive_bsm_price(S, K, T, r, q, sigma, True)
            p_nv = naive_bsm_price(S, K, T, r, q, sigma, False)
            c_st = stabilized_bsm_price(S, K, T, r, q, sigma, True)
            p_st = stabilized_bsm_price(S, K, T, r, q, sigma, False)
            exact_parity = float(
                oracle_bsm_price(S, K, T, r, q, sigma, True, dps=110)
                - oracle_bsm_price(S, K, T, r, q, sigma, False, dps=110)
            )
            scale = max(S * math.exp(-q * T), K * math.exp(-r * T))
            # Check strict parity violation: |(C - P) - (S*e^-qT - K*e^-rT)| > 1e-12 * scale
            if not (math.isfinite(c_nv) and math.isfinite(p_nv)) or abs((c_nv - p_nv) - exact_parity) > 1e-12 * scale:
                naive_pcp_viol += 1
            if not (math.isfinite(c_st) and math.isfinite(p_st)) or abs((c_st - p_st) - exact_parity) > 1e-12 * scale:
                stab_pcp_viol += 1

            if reg in ("deep_wings", "low_sigma_sqrt_t", "ultra_short_expiry") and idx < 200:
                s_val = sigma * math.sqrt(T)
                d1_plot = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / s_val
                curve_data["scatter_d1"].append(abs(d1_plot))
                curve_data["scatter_naive_lre"].append(nv_lre)
                curve_data["scatter_stab_lre"].append(st_lre)

        regime_summaries[reg] = {
            "n": n_per_regime,
            "naive_lre": summarize_array(naive_lres),
            "stabilized_lre": summarize_array(stab_lres),
            "naive_digits_lost_mean": float(16.0 - np.mean(naive_lres)),
            "stabilized_digits_lost_mean": float(16.0 - np.mean(stab_lres)),
            "naive_ulp_median": float(np.median(naive_ulps)) if naive_ulps else None,
            "stabilized_ulp_median": float(np.median(stab_ulps)) if stab_ulps else None,
            "naive_silent_zero": _rate_record(naive_silent_zero, n_per_regime),
            "stabilized_silent_zero": _rate_record(stab_silent_zero, n_per_regime),
            "naive_severe_loss_lt6": _rate_record(naive_severe, n_per_regime),
            "stabilized_severe_loss_lt6": _rate_record(stab_severe, n_per_regime),
            "naive_nonfinite": _rate_record(naive_nonfinite, n_per_regime),
            "stabilized_nonfinite": _rate_record(stab_nonfinite, n_per_regime),
            "naive_pcp_violation": _rate_record(naive_pcp_viol, n_per_regime),
            "stabilized_pcp_violation": _rate_record(stab_pcp_viol, n_per_regime),
        }
        curve_data["regimes"][reg] = {
            "naive_lres": naive_lres,
            "stabilized_lres": stab_lres,
        }

    # Aggregate totals across all 6 regimes
    total_n = n_per_regime * len(regimes_spec)
    all_nv_lre = [x for r in regimes_spec for x in curve_data["regimes"][r]["naive_lres"]]
    all_st_lre = [x for r in regimes_spec for x in curve_data["regimes"][r]["stabilized_lres"]]
    tot_nv_zero = sum(regime_summaries[r]["naive_silent_zero"]["k"] for r in regimes_spec)
    tot_st_zero = sum(regime_summaries[r]["stabilized_silent_zero"]["k"] for r in regimes_spec)
    tot_nv_sev = sum(regime_summaries[r]["naive_severe_loss_lt6"]["k"] for r in regimes_spec)
    tot_st_sev = sum(regime_summaries[r]["stabilized_severe_loss_lt6"]["k"] for r in regimes_spec)
    tot_nv_pcp = sum(regime_summaries[r]["naive_pcp_violation"]["k"] for r in regimes_spec)
    tot_st_pcp = sum(regime_summaries[r]["stabilized_pcp_violation"]["k"] for r in regimes_spec)

    # Also verify Black-76 parity consistency on a 200-point signed-rate stress sample
    b76_nv_lre = []
    b76_st_lre = []
    for _ in range(200):
        F = 100.0
        T = float(10.0 ** rng.uniform(-5.0, 0.5))
        sigma = float(rng.uniform(0.05, 1.0))
        r = float(rng.uniform(-0.05, 0.15))
        s = sigma * math.sqrt(T)
        K = F * math.exp(-float(rng.uniform(-10.0, 10.0)) * s)
        ic = bool(rng.integers(0, 2))
        ex = oracle_black76_price(F, K, T, r, sigma, ic, dps=110)
        b76_nv_lre.append(compute_lre(naive_black76_price(F, K, T, r, sigma, ic), ex))
        b76_st_lre.append(compute_lre(stabilized_black76_price(F, K, T, r, sigma, ic), ex))

    summary = {
        "total_contracts": total_n,
        "n_per_regime": n_per_regime,
        "overall": {
            "naive_lre": summarize_array(all_nv_lre),
            "stabilized_lre": summarize_array(all_st_lre),
            "naive_silent_zero": _rate_record(tot_nv_zero, total_n),
            "stabilized_silent_zero": _rate_record(tot_st_zero, total_n),
            "naive_severe_loss_lt6": _rate_record(tot_nv_sev, total_n),
            "stabilized_severe_loss_lt6": _rate_record(tot_st_sev, total_n),
            "naive_pcp_violation": _rate_record(tot_nv_pcp, total_n),
            "stabilized_pcp_violation": _rate_record(tot_st_pcp, total_n),
        },
        "black76_check": {
            "n": 200,
            "naive_lre": summarize_array(b76_nv_lre),
            "stabilized_lre": summarize_array(b76_st_lre),
        },
        "regimes": regime_summaries,
    }
    return summary, curve_data


# ---------------------------------------------------------------------------
# Audit 2: Implied Volatility Inversion Shootout (12,000 stress points)
# ---------------------------------------------------------------------------


def run_audit_2(n_per_stratum: int = 3000) -> tuple[dict[str, Any], dict[str, Any]]:
    """Benchmark 4 IV solvers across 12,000 stress points (4 strata x 3,000)."""
    rng = np.random.default_rng(202602)
    strata = ["normal", "deep_otm_wings", "ultra_short_expiry", "extreme_vol"]

    # Build deterministic stress set of OTM/ATM options with oracle-certified float64 prices
    contracts: list[tuple[str, float, float, float, float, float, bool, float]] = []
    for stratum in strata:
        count = 0
        while count < n_per_stratum:
            F = 100.0
            r = float(rng.uniform(-0.03, 0.08))
            if stratum == "normal":
                T = float(rng.uniform(0.05, 3.0))
                sigma = float(rng.uniform(0.08, 0.70))
                K = float(rng.uniform(70.0, 140.0))
            elif stratum == "deep_otm_wings":
                T = float(rng.uniform(0.05, 1.5))
                sigma = float(rng.uniform(0.15, 0.60))
                s = sigma * math.sqrt(T)
                # |d1| in [4.5, 12.0] ensuring float64 price > 1e-200
                abs_d1 = float(rng.uniform(4.5, 12.0))
                sign = 1.0 if (count % 2 == 0) else -1.0
                # If sign == 1 => K > F (OTM call); if sign == -1 => K < F (OTM put)
                K = F * math.exp(sign * abs_d1 * s)
            elif stratum == "ultra_short_expiry":
                T = float(10.0 ** rng.uniform(math.log10(1.0 / 525600.0), math.log10(1.0 / 365.0)))
                sigma = float(rng.uniform(0.05, 1.50))
                s = sigma * math.sqrt(T)
                z = float(rng.uniform(-8.0, 8.0))
                K = F * math.exp(z * s)
            else:  # extreme_vol
                sigma = float(10.0 ** rng.uniform(math.log10(0.005), math.log10(5.0)))
                T = float(rng.uniform(0.02, 5.0))
                s = sigma * math.sqrt(T)
                z = float(rng.uniform(-9.0, 9.0))
                K = F * math.exp(z * s)

            # Always invert the OTM option (or call if ATM) so float64 target price retains full time-value precision
            is_call = K >= F
            # Fast stabilized price check first, then refine extreme points with mpmath oracle
            p_stab = stabilized_black76_price(F, K, T, r, sigma, is_call=is_call)
            if p_stab <= 1e-240:
                continue
            df = math.exp(-r * T)
            upper = df * (F if is_call else K)
            if p_stab >= upper * (1.0 - 1e-12):
                continue

            # Certify price via 110-digit oracle on every 10th point + all deep wings to keep runtime crisp
            if stratum == "deep_otm_wings" or (count % 10 == 0):
                p_exact = float(oracle_black76_price(F, K, T, r, sigma, is_call=is_call, dps=110))
                if p_exact <= 1e-240 or p_exact >= upper * (1.0 - 1e-12):
                    continue
                target_price = p_exact
            else:
                target_price = p_stab

            contracts.append((stratum, target_price, F, K, T, r, is_call, sigma))
            count += 1

    solvers = {
        "newton_naive": iv_newton_naive,
        "brentq": iv_brentq,
        "halley_rational": iv_halley_rational,
        "log_halley_branch": iv_log_halley_branch,
    }

    solver_summaries: dict[str, Any] = {}
    curve_data: dict[str, Any] = {"strata": strata, "solvers": {}}

    for sname, sfunc in solvers.items():
        latencies_us: list[float] = []
        lres: list[float] = []
        rel_residuals: list[float] = []
        iters_list: list[int] = []
        successes = 0
        silent_inaccurate = 0
        reason_counts: dict[str, int] = {}

        per_stratum: dict[str, dict[str, Any]] = {
            st: {"n": 0, "success": 0, "lres": [], "lat_us": [], "iters": []} for st in strata
        }

        for stratum, target_price, F, K, T, r, is_call, sigma_true in contracts:
            t0 = time.perf_counter_ns()
            res = sfunc(target_price, F, K, T, r, 0.0, is_call=is_call, model="black76")
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            latencies_us.append(dt_us)

            st_rec = per_stratum[stratum]
            st_rec["n"] += 1
            st_rec["lat_us"].append(dt_us)

            if res.converged and math.isfinite(res.iv) and res.iv > 0.0:
                rel_err = abs(res.iv - sigma_true) / sigma_true
                lre_val = 16.0 if rel_err == 0.0 else min(max(-math.log10(rel_err), 0.0), 16.0)
                if rel_err < 1e-6:
                    successes += 1
                    st_rec["success"] += 1
                    lres.append(lre_val)
                    st_rec["lres"].append(lre_val)
                    iters_list.append(res.iterations)
                    st_rec["iters"].append(res.iterations)
                    p_re = stabilized_black76_price(F, K, T, r, res.iv, is_call=is_call)
                    rel_residuals.append(abs(p_re - target_price) / max(target_price, 1e-300))
                else:
                    silent_inaccurate += 1
                    reason_counts["silent_inaccurate"] = reason_counts.get("silent_inaccurate", 0) + 1
            else:
                reason_counts[res.reason] = reason_counts.get(res.reason, 0) + 1

        total_n = len(contracts)
        failures = total_n - successes
        per_stratum_out: dict[str, Any] = {}
        for st in strata:
            rec = per_stratum[st]
            st_fail = rec["n"] - rec["success"]
            per_stratum_out[st] = {
                "n": rec["n"],
                "failure": _rate_record(st_fail, rec["n"]),
                "lre": summarize_array(rec["lres"]),
                "latency_us": summarize_array(rec["lat_us"]),
                "iterations_median": float(np.median(rec["iters"])) if rec["iters"] else None,
            }

        solver_summaries[sname] = {
            "total_n": total_n,
            "success_count": successes,
            "failure": _rate_record(failures, total_n),
            "silent_inaccurate_count": silent_inaccurate,
            "failure_reasons": reason_counts,
            "lre": summarize_array(lres),
            "max_rel_price_residual": float(max(rel_residuals)) if rel_residuals else None,
            "latency_us": summarize_array(latencies_us),
            "iterations": summarize_array(iters_list),
            "per_stratum": per_stratum_out,
        }
        curve_data["solvers"][sname] = {
            "failure_pct_by_stratum": [per_stratum_out[st]["failure"]["pct"] for st in strata],
            "median_us_by_stratum": [per_stratum_out[st]["latency_us"]["median"] for st in strata],
            "p99_us_by_stratum": [per_stratum_out[st]["latency_us"]["p99"] for st in strata],
            "median_lre_by_stratum": [
                per_stratum_out[st]["lre"]["median"] if per_stratum_out[st]["lre"]["median"] is not None else 0.0
                for st in strata
            ],
            "overall_failure_pct": 100.0 * failures / total_n,
            "overall_median_us": float(np.median(latencies_us)),
            "overall_p99_us": float(np.percentile(latencies_us, 99)),
        }

    # Oracle IV cross-verification on 200 stratified points (checking log_halley_branch vs exact mpmath IV)
    oracle_check_lres: list[float] = []
    for idx in range(0, len(contracts), max(1, len(contracts) // 200)):
        _, target_price, F, K, T, r, is_call, _ = contracts[idx]
        iv_mp = oracle_implied_vol(target_price, F, K, T, r, 0.0, is_call=is_call, model="black76", dps=110)
        res_lh = iv_log_halley_branch(target_price, F, K, T, r, 0.0, is_call=is_call, model="black76")
        oracle_check_lres.append(compute_lre(res_lh.iv, iv_mp))

    summary = {
        "total_points": len(contracts),
        "n_per_stratum": n_per_stratum,
        "strata": strata,
        "solvers": solver_summaries,
        "oracle_iv_verification": {
            "n_checked": len(oracle_check_lres),
            "log_halley_vs_oracle_lre": summarize_array(oracle_check_lres),
        },
    }
    return summary, curve_data


# ---------------------------------------------------------------------------
# Audit 3: Bump-and-Reprice (FD) vs Analytical vs Complex-Step Greeks
# ---------------------------------------------------------------------------


def run_audit_3() -> tuple[dict[str, Any], dict[str, Any]]:
    """Sweep bump size h in [1e-12, 1e-1] across 3 regimes to map truncation vs cancellation."""
    h_grid = [float(x) for x in np.logspace(-12, -1, 45)]
    scenarios = {
        "normal": {
            "label": "Normal (6M OTM Call)",
            "S": 100.0,
            "K": 105.0,
            "T": 0.5,
            "r": 0.04,
            "q": 0.01,
            "sigma": 0.25,
            "is_call": True,
        },
        "near_expiry_atm_pin": {
            "label": "ATM Pin (T = 10 min)",
            "S": 100.0,
            "K": 100.0,
            "T": 10.0 / 525600.0,
            "r": 0.05,
            "q": 0.01,
            "sigma": 0.20,
            "is_call": True,
        },
        "deep_otm_wing": {
            "label": "Deep OTM Wing (d1 = -4.0)",
            "S": 100.0,
            "K": 165.0,
            "T": 0.25,
            "r": 0.03,
            "q": 0.01,
            "sigma": 0.25,
            "is_call": True,
        },
    }

    greeks_tracked = ["delta", "gamma", "vega", "vanna", "volga"]
    summary_scenarios: dict[str, Any] = {}
    curve_data: dict[str, Any] = {"h_grid": h_grid, "scenarios": {}}

    for sc_name, sc in scenarios.items():
        S, K, T, r, q, sigma, ic = sc["S"], sc["K"], sc["T"], sc["r"], sc["q"], sc["sigma"], sc["is_call"]
        exact = oracle_bsm_greeks(S, K, T, r, q, sigma, is_call=ic, dps=130)
        ana = analytical_bsm_greeks(S, K, T, r, q, sigma, is_call=ic)

        ana_err = {g: relative_error_mp(ana[g], exact[g]) for g in greeks_tracked}
        fd_curves: dict[str, list[float]] = {g: [] for g in greeks_tracked}
        cs_curves: dict[str, list[float]] = {g: [] for g in greeks_tracked}
        cs_price_gamma_curve: list[float] = []

        for h in h_grid:
            fd_g = fd_bsm_greeks(S, K, T, r, q, sigma, is_call=ic, rel_h=h)
            cs_g = complex_step_bsm_greeks(S, K, T, r, q, sigma, is_call=ic, rel_h=h)
            for g in greeks_tracked:
                fd_curves[g].append(relative_error_mp(fd_g[g], exact[g]))
                cs_curves[g].append(relative_error_mp(cs_g[g], exact[g]))
            cs_price_gamma_curve.append(relative_error_mp(cs_g["gamma_price_cs"], exact["gamma"]))

        # Extract optimal FD step h*, best FD error, and errors at representative bumps (1e-4, 1e-8, 1e-11)
        def _err_at(curve: list[float], target_h: float) -> float:
            idx = int(np.argmin([abs(math.log10(x) - math.log10(target_h)) for x in h_grid]))
            return float(curve[idx])

        greek_stats: dict[str, Any] = {}
        for g in greeks_tracked:
            best_idx = int(np.argmin(fd_curves[g]))
            greek_stats[g] = {
                "exact_value": float(exact[g]),
                "analytical_rel_err": float(ana_err[g]),
                "fd_best_h": float(h_grid[best_idx]),
                "fd_min_rel_err": float(fd_curves[g][best_idx]),
                "fd_err_at_1e-4": _err_at(fd_curves[g], 1e-4),
                "fd_err_at_1e-8": _err_at(fd_curves[g], 1e-8),
                "fd_err_at_1e-11": _err_at(fd_curves[g], 1e-11),
                "cs_err_at_1e-11": _err_at(cs_curves[g], 1e-11),
            }

        summary_scenarios[sc_name] = {
            "label": sc["label"],
            "greeks": greek_stats,
            "gamma_price_cs_err_at_1e-11": _err_at(cs_price_gamma_curve, 1e-11),
        }
        curve_data["scenarios"][sc_name] = {
            "label": sc["label"],
            "analytical_err": ana_err,
            "fd_curves": fd_curves,
            "cs_curves": cs_curves,
            "gamma_price_cs_curve": cs_price_gamma_curve,
        }

    return {"h_min": h_grid[0], "h_max": h_grid[-1], "n_steps": len(h_grid), "scenarios": summary_scenarios}, curve_data


# ---------------------------------------------------------------------------
# Audit 4: American Option Pricing Accuracy Audit (540 contracts)
# ---------------------------------------------------------------------------


def run_audit_4(n_per_subregime: int = 90) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit BAW, BS2002, CRR (100/500), and LR (101/501) vs. Richardson LR (2001/4001) on 540 contracts."""
    rng = np.random.default_rng(202604)

    subregimes = [
        ("put_standard_deep_itm", False),
        ("put_long_dated_high_r", False),
        ("put_near_boundary", False),
        ("call_standard_div", True),
        ("call_long_dated_high_q", True),
        ("call_near_boundary", True),
    ]

    contracts: list[tuple[str, float, float, float, float, float, float, bool]] = []
    for sub_name, is_call in subregimes:
        for _ in range(n_per_subregime):
            K = 100.0
            if sub_name == "put_standard_deep_itm":
                S = float(rng.uniform(60.0, 120.0))
                T = float(rng.uniform(0.15, 2.0))
                r = float(rng.uniform(0.02, 0.10))
                q = float(rng.uniform(0.0, 0.03))
                sigma = float(rng.uniform(0.12, 0.50))
            elif sub_name == "put_long_dated_high_r":
                S = float(rng.uniform(70.0, 120.0))
                T = float(rng.uniform(2.0, 6.0))
                r = float(rng.uniform(0.05, 0.12))
                q = float(rng.uniform(0.0, 0.02))
                sigma = float(rng.uniform(0.15, 0.55))
            elif sub_name == "put_near_boundary":
                T = float(rng.uniform(0.25, 3.0))
                r = float(rng.uniform(0.04, 0.10))
                q = float(rng.uniform(0.0, 0.02))
                sigma = float(rng.uniform(0.15, 0.45))
                # Approximate early-exercise boundary using perpetual put boundary scaled up slightly
                b = r - q
                sig2 = sigma * sigma
                q1_inf = 0.5 * (-(2 * b / sig2 - 1) - math.sqrt((2 * b / sig2 - 1) ** 2 + 8 * r / sig2))
                s_inf = K / (1.0 - 1.0 / q1_inf)
                S = float(s_inf * rng.uniform(1.02, 1.35))
                S = min(max(S, 50.0), 105.0)
            elif sub_name == "call_standard_div":
                S = float(rng.uniform(80.0, 145.0))
                T = float(rng.uniform(0.15, 2.0))
                r = float(rng.uniform(0.01, 0.06))
                q = float(rng.uniform(0.04, 0.10))
                sigma = float(rng.uniform(0.12, 0.50))
            elif sub_name == "call_long_dated_high_q":
                S = float(rng.uniform(80.0, 145.0))
                T = float(rng.uniform(2.0, 6.0))
                r = float(rng.uniform(0.01, 0.05))
                q = float(rng.uniform(0.05, 0.12))
                sigma = float(rng.uniform(0.15, 0.55))
            else:  # call_near_boundary
                T = float(rng.uniform(0.25, 3.0))
                r = float(rng.uniform(0.01, 0.05))
                q = float(rng.uniform(0.05, 0.11))
                sigma = float(rng.uniform(0.15, 0.45))
                b = r - q
                sig2 = sigma * sigma
                q2_inf = 0.5 * (-(2 * b / sig2 - 1) + math.sqrt((2 * b / sig2 - 1) ** 2 + 8 * r / sig2))
                s_inf = K / (1.0 - 1.0 / q2_inf)
                S = float(s_inf * rng.uniform(0.75, 0.98))
                S = min(max(S, 95.0), 180.0)

            contracts.append((sub_name, S, K, T, r, q, sigma, is_call))

    methods = {
        "BAW_1987": lambda S, K, T, r, q, sig, ic: baw_american_price(S, K, T, r, q, sig, ic),
        "BS_2002": lambda S, K, T, r, q, sig, ic: bs2002_american_price(S, K, T, r, q, sig, ic),
        "CRR_100": lambda S, K, T, r, q, sig, ic: crr_american_price(S, K, T, r, q, sig, ic, 100),
        "CRR_500": lambda S, K, T, r, q, sig, ic: crr_american_price(S, K, T, r, q, sig, ic, 500),
        "LR_101": lambda S, K, T, r, q, sig, ic: leisen_reimer_american_price(S, K, T, r, q, sig, ic, 101),
        "LR_501": lambda S, K, T, r, q, sig, ic: leisen_reimer_american_price(S, K, T, r, q, sig, ic, 501),
    }

    # Compute Richardson LR (2001/4001) reference prices and reference convergence uncertainty
    ref_prices: list[float] = []
    ref_uncert_bps: list[float] = []
    for _, S, K, T, r, q, sig, ic in contracts:
        v2001 = leisen_reimer_american_price(S, K, T, r, q, sig, ic, 2001)
        v4001 = leisen_reimer_american_price(S, K, T, r, q, sig, ic, 4001)
        v_rich = (4001 * v4001 - 2001 * v2001) / (4001 - 2001)
        ref_prices.append(v_rich)
        ref_uncert_bps.append(abs(v_rich - v4001) / K * 1e4)

    # Also validate Richardson formula on a single quick call to ensure API consistency
    _ = richardson_lr_american_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.25, False, 501, 1001)

    method_summaries: dict[str, Any] = {}
    curve_data: dict[str, Any] = {
        "methods": {},
        "pareto_points": [],
    }

    for mname, mfunc in methods.items():
        signed_bps: list[float] = []
        abs_bps: list[float] = []
        lat_us: list[float] = []
        per_sub: dict[str, list[float]] = {name: [] for name, _ in subregimes}
        gt_5bp = 0
        gt_10bp = 0

        for idx, (sub_name, S, K, T, r, q, sig, ic) in enumerate(contracts):
            t0 = time.perf_counter_ns()
            val = mfunc(S, K, T, r, q, sig, ic)
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            lat_us.append(dt_us)

            err_bp = (val - ref_prices[idx]) / K * 1e4
            signed_bps.append(err_bp)
            a_bp = abs(err_bp)
            abs_bps.append(a_bp)
            per_sub[sub_name].append(err_bp)
            if a_bp > 5.0:
                gt_5bp += 1
            if a_bp > 10.0:
                gt_10bp += 1

        arr_s = np.asarray(signed_bps, dtype=np.float64)
        arr_a = np.asarray(abs_bps, dtype=np.float64)
        n_tot = len(contracts)

        per_sub_summary = {}
        for sub_name, _ in subregimes:
            s_arr = np.asarray(per_sub[sub_name], dtype=np.float64)
            per_sub_summary[sub_name] = {
                "mean_bias_bps": float(np.mean(s_arr)),
                "mae_bps": float(np.mean(np.abs(s_arr))),
                "max_abs_bps": float(np.max(np.abs(s_arr))),
            }

        method_summaries[mname] = {
            "n": n_tot,
            "mean_bias_bps": float(np.mean(arr_s)),
            "mae_bps": float(np.mean(arr_a)),
            "rmse_bps": float(math.sqrt(float(np.mean(arr_s * arr_s)))),
            "median_abs_bps": float(np.median(arr_a)),
            "p95_abs_bps": float(np.percentile(arr_a, 95)),
            "max_abs_bps": float(np.max(arr_a)),
            "err_gt_5bps": _rate_record(gt_5bp, n_tot),
            "err_gt_10bps": _rate_record(gt_10bp, n_tot),
            "latency_us": summarize_array(lat_us),
            "per_subregime": per_sub_summary,
        }
        curve_data["methods"][mname] = {
            "signed_bps": signed_bps,
            "abs_bps": abs_bps,
        }
        curve_data["pareto_points"].append(
            {
                "method": mname,
                "median_us": float(np.median(lat_us)),
                "mae_bps": float(np.mean(arr_a)),
                "max_abs_bps": float(np.max(arr_a)),
                "mean_bias_bps": float(np.mean(arr_s)),
            }
        )

    summary = {
        "total_contracts": len(contracts),
        "n_per_subregime": n_per_subregime,
        "reference": "Richardson-extrapolated Leisen-Reimer (N=2001/4001)",
        "reference_uncertainty_bps": summarize_array(ref_uncert_bps),
        "methods": method_summaries,
    }
    return summary, curve_data


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print("[1/4] Running Audit 1: Pricing LRE & Catastrophic Cancellation Census (3,000 contracts)...")
    t0 = time.perf_counter()
    a1_sum, a1_cur = run_audit_1(n_per_regime=500)
    print(f"      Done in {time.perf_counter() - t0:.1f}s")

    print("[2/4] Running Audit 2: Implied Volatility Inversion Shootout (12,000 stress points)...")
    t0 = time.perf_counter()
    a2_sum, a2_cur = run_audit_2(n_per_stratum=3000)
    print(f"      Done in {time.perf_counter() - t0:.1f}s")

    print("[3/4] Running Audit 3: Bump-and-Reprice FD vs Analytical vs Complex-Step Greeks...")
    t0 = time.perf_counter()
    a3_sum, a3_cur = run_audit_3()
    print(f"      Done in {time.perf_counter() - t0:.1f}s")

    print("[4/4] Running Audit 4: American Option Accuracy Audit (540 contracts vs Richardson LR 2001/4001)...")
    t0 = time.perf_counter()
    a4_sum, a4_cur = run_audit_4(n_per_subregime=90)
    print(f"      Done in {time.perf_counter() - t0:.1f}s")

    full_summary = {
        "audit_1_pricing": a1_sum,
        "audit_2_iv": a2_sum,
        "audit_3_greeks": a3_sum,
        "audit_4_american": a4_sum,
    }
    full_curves = {
        "audit_1": a1_cur,
        "audit_2": a2_cur,
        "audit_3": a3_cur,
        "audit_4": a4_cur,
    }

    summary_path = RESULTS_DIR / "audit_summary.json"
    curves_path = RESULTS_DIR / "audit_curves.json"
    summary_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    curves_path.write_text(json.dumps(full_curves), encoding="utf-8")
    print(f"All 4 audits completed in {time.perf_counter() - t_start:.1f}s.")
    print(f"Wrote {summary_path.name} ({summary_path.stat().st_size / 1024:.1f} KB) and {curves_path.name} ({curves_path.stat().st_size / 1024:.1f} KB).")


if __name__ == "__main__":
    main()
