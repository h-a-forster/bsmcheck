"""Tests for naive vs. tail-stabilized float64 pricers and stats helpers."""

from __future__ import annotations

import math

import pytest

from bsmcheck.oracle import oracle_black76_price, oracle_bsm_price
from bsmcheck.pricing import (
    naive_black76_price,
    naive_bsm_price,
    normalized_black_otm_log_and_ratio,
    stabilized_black76_price,
    stabilized_bsm_price,
)
from bsmcheck.stats import clopper_pearson_ci, compute_lre, ulp_distance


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
