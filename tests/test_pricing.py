"""Tests for naive vs. tail-stabilized float64 pricers and stats helpers."""

from __future__ import annotations

import math

import pytest

from bsmcheck.oracle import oracle_black76_price, oracle_bsm_price
from bsmcheck.pricing import (
    _erfcx_diff_positive,
    naive_black76_price,
    naive_bsm_price,
    normalized_black_otm_float64,
    normalized_black_otm_log_and_ratio,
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


@pytest.mark.parametrize(
    "S,K,T,r,q,sigma,is_call,min_lre",
    [
        (100.0, 105.0, 0.5, 0.03, 0.01, 0.25, True, 14.5),
        (100.0, 100.0, 1.0 / 525600.0, 0.05, 0.02, 0.05, True, 14.5),
        (100.0, 100.001, 1.0 / 8760.0, 0.0, 0.0, 0.05, False, 14.5),
        (100.0, 450.0, 0.25, 0.02, 0.0, 0.30, True, 12.5),
        (100.0, 120.0, 2.0, -0.04, 0.02, 5.0, False, 14.5),
        (100.0, 99.99, 1e-4, 0.12, 0.03, 0.01, True, 13.0),
    ],
)
def test_stabilized_bsm_accuracy(
    S: float, K: float, T: float, r: float, q: float, sigma: float, is_call: bool, min_lre: float
) -> None:
    exact = oracle_bsm_price(S, K, T, r, q, sigma, is_call=is_call)
    stab = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=is_call)
    lre = compute_lre(stab, exact)
    assert lre >= min_lre, f"Expected LRE >= {min_lre}, got {lre:.2f} (stab={stab}, exact={float(exact)})"


def test_stabilized_beats_naive_on_atm_tiny_vol() -> None:
    """Naive norm.cdf suffers severe cancellation near ATM with tiny sigma*sqrt(T); stabilized does not."""
    S, K, T, r, q, sigma = 100.0, 100.0, 1.0 / 525600.0, 0.0, 0.0, 0.005
    exact = oracle_bsm_price(S, K, T, r, q, sigma, True)
    naive = naive_bsm_price(S, K, T, r, q, sigma, True)
    stab = stabilized_bsm_price(S, K, T, r, q, sigma, True)
    assert compute_lre(stab, exact) > 15.0
    assert compute_lre(naive, exact) < 12.0


def test_stabilized_black76_put_call_parity() -> None:
    F, K, T, r, sigma = 100.0, 350.0, 0.25, 0.04, 0.25
    c = stabilized_black76_price(F, K, T, r, sigma, True)
    p = stabilized_black76_price(F, K, T, r, sigma, False)
    expected_diff = math.exp(-r * T) * (F - K)
    assert abs((c - p) - expected_diff) <= 1e-13 * max(F, K)
    # Also verify exact agreement with oracle
    ex_c = oracle_black76_price(F, K, T, r, sigma, True)
    assert compute_lre(c, ex_c) >= 12.5
    assert naive_black76_price(F, K, T, r, sigma, True) >= 0.0


def test_log_and_ratio_underflow_free() -> None:
    """Log-price helper stays finite even when raw option price is ~1e-400 (sub-float64)."""
    # abs_x = 1.5, s = 0.05 => h = 30 => exp(-h^2/2) ~ exp(-450) ~ 1e-196 (and h=40 -> 1e-348)
    log_b, ratio = normalized_black_otm_log_and_ratio(2.0, 0.05)
    assert math.isfinite(log_b) and log_b < -750.0
    assert math.isfinite(ratio) and ratio > 0.0


def test_stats_helpers() -> None:
    lo, hi = clopper_pearson_ci(0, 100, alpha=0.05)
    assert lo == 0.0 and 0.03 < hi < 0.04
    lo_all, hi_all = clopper_pearson_ci(100, 100, alpha=0.05)
    assert hi_all == 1.0 and 0.96 < lo_all < 0.97
    assert ulp_distance(1.0, 1.0) == 0
    assert ulp_distance(1.0, math.nextafter(1.0, 2.0)) == 1
    assert ulp_distance(math.nan, 1.0) is None


def test_stabilized_pricers_avoid_sqrt_fk_overflow() -> None:
    """Large S and K (> 1.34e154) must not overflow intermediate F * K inside sqrt."""
    S, K, T, r, q, sigma = 1e155, 1e155, 1.0, 0.05, 0.01, 0.20
    exact_bsm = oracle_bsm_price(S, K, T, r, q, sigma, is_call=True)
    stab_bsm = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=True)
    assert math.isfinite(stab_bsm)
    assert compute_lre(stab_bsm, exact_bsm) > 14.0

    exact_b76 = oracle_black76_price(S, K, T, r, sigma, is_call=True)
    stab_b76 = stabilized_black76_price(S, K, T, r, sigma, is_call=True)
    assert math.isfinite(stab_b76)
    assert compute_lre(stab_b76, exact_b76) > 14.0


def test_stabilized_bsm_large_rt_extreme_ratios_and_zero_vol() -> None:
    """Discounted-coordinate stabilized_bsm_price must handle large r*T, extreme S/K, and sigma==0 without cancellation."""
    # Large r*T where F = S*exp((r-q)*T) would overflow or df = exp(-r*T) would underflow
    assert stabilized_bsm_price(100.0, 100.0, 1412.0, 0.5, 0.0, 0.2, True) == 100.0
    assert stabilized_bsm_price(100.0, 100.0, 1600.0, 0.5, 0.0, 0.2, True) == 100.0
    p_low = stabilized_bsm_price(100.0, 100.0, 1600.0, 0.5, 0.4, 0.2, True)
    ex_low = oracle_bsm_price(100.0, 100.0, 1600.0, 0.5, 0.4, 0.2, True)
    assert compute_lre(p_low, ex_low) > 13.0

    # Extreme F/K ratios where F/K underflows or overflows float64
    p_b76 = stabilized_black76_price(1e-200, 1e200, 1.0, 0.0, 50.0, True)
    ex_b76 = oracle_black76_price(1e-200, 1e200, 1.0, 0.0, 50.0, True)
    assert compute_lre(p_b76, ex_b76) > 12.0

    p_put = stabilized_bsm_price(1e200, 1e-200, 1.0, 0.0, 0.0, 50.0, False)
    ex_put = oracle_bsm_price(1e200, 1e-200, 1.0, 0.0, 0.0, 50.0, False)
    assert compute_lre(p_put, ex_put) > 12.0

    # sigma == 0 near ATM must use stabilized intrinsic (monotone in sigma)
    p0 = stabilized_bsm_price(100.0, 100.0, 1e-15, 0.05, 0.0, 0.0, True)
    ex0 = oracle_bsm_price(100.0, 100.0, 1e-15, 0.05, 0.0, 0.0, True)
    assert compute_lre(p0, ex0) > 15.0
    assert stabilized_bsm_price(100.0, 100.0, 1e-12, 0.05, 0.0, 0.0, True) <= stabilized_bsm_price(
        100.0, 100.0, 1e-12, 0.05, 0.0, 1e-30, True
    )

    # Monotonicity in K for large x (no expm1(x) ULP jitter)
    c_lo = stabilized_bsm_price(0.0003073, 2.682e-8, 500.0, 0.1155, -0.1301, 2.552e-7, True)
    c_hi = stabilized_bsm_price(0.0003073, 2.682e-8 * (1.0 + 1e-6), 500.0, 0.1155, -0.1301, 2.552e-7, True)
    assert c_hi <= c_lo

    # Underflowing s = sigma * sqrt(T) in naive pricers must not raise ZeroDivisionError
    assert naive_bsm_price(100.0, 100.0, 1e-300, 0.0, 0.0, 1e-300, True) == 0.0
    assert naive_black76_price(100.0, 100.0, 1e-300, 0.0, 1e-300, True) == 0.0

    # B3: when both S_disc and K_disc overflow to +inf, ITM intrinsic must return +inf (not inf - inf = nan)
    assert math.isinf(stabilized_bsm_price(110.0, 100.0, 10.0, -100.0, -100.0, 0.0, True))
    assert math.isinf(stabilized_bsm_price(110.0, 100.0, 10.0, -100.0, -100.0, 0.2, True))
    assert math.isinf(stabilized_bsm_price(90.0, 100.0, 10.0, -100.0, -100.0, 0.0, False))
    assert math.isinf(stabilized_bsm_price(90.0, 100.0, 10.0, -100.0, -100.0, 0.2, False))

    # Extreme discounting in stabilized_black76_price must return inf/0 cleanly without OverflowError
    assert math.isinf(stabilized_black76_price(100.0, 100.0, 10.0, -100.0, 0.2, True))
    assert stabilized_black76_price(100.0, 100.0, 10.0, 100.0, 0.2, True) == 0.0


def test_log_and_ratio_extreme_abs_x_and_erfcx_diff_hypot() -> None:
    """normalized_black_otm_log_and_ratio avoids underflow for abs_x > 1490 and cancellation for large s."""
    lb, rat = normalized_black_otm_log_and_ratio(1500.0, 60.0)
    assert math.isfinite(lb) and abs(lb + 750.0) < 1e-4
    assert math.isfinite(rat) and rat > 0.0

    lb_atm, _ = normalized_black_otm_log_and_ratio(0.0, 20.0)
    assert lb_atm < 0.0 and abs(lb_atm + 1.523970604832105e-23) / 1.523970604832105e-23 < 1e-10

    lb_tiny, _ = normalized_black_otm_log_and_ratio(1e-12, 20.0)
    assert abs(lb_tiny + 5e-13) / 5e-13 < 1e-10

    assert _erfcx_diff_positive(1e155, 1e154) > 0.0


def test_pricing_and_stats_input_validation_and_edge_cases() -> None:
    """Reject NaN/Inf/bool/non-bool is_call; verify Clopper-Pearson tiny alpha and summarize_array scaling."""
    for fn in (naive_bsm_price, stabilized_bsm_price):
        with pytest.raises(ValueError):
            fn(math.nan, 100.0, 1.0, 0.05, 0.0, 0.2, True)
        with pytest.raises(ValueError):
            fn(True, 100.0, 1.0, 0.05, 0.0, 0.2, True)
        with pytest.raises(ValueError):
            fn(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, is_call="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        normalized_black_otm_float64(-1.0, 0.5)

    # Clopper-Pearson uses isf(alpha/2) so alpha=1e-16 stays accurate
    lo, hi = clopper_pearson_ci(0, 100, alpha=1e-16)
    assert lo == 0.0 and abs(hi - 0.3129478546694859) < 1e-12
    for bad_cp in ((1.5, 10, 0.05), (True, 10, 0.05), (5, math.inf, 0.05)):
        with pytest.raises(ValueError):
            clopper_pearson_ci(*bad_cp)  # type: ignore[arg-type]

    # compute_lre / relative_error_mp reject non-finite exact reference
    with pytest.raises(ValueError):
        compute_lre(1.0, float("nan"))
    with pytest.raises(ValueError):
        relative_error_mp(1.0, float("inf"))

    # summarize_array handles extreme finite float64 without overflow
    s = summarize_array([-1e308, 1e308])
    assert math.isfinite(s["mean"]) and s["p05"] < s["p95"]
    s2 = summarize_array([1e308, 1e308])
    assert math.isfinite(s2["mean"]) and math.isfinite(s2["median"])
