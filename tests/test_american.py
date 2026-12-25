"""Tests for American option pricing models (BAW, BS2002, CRR, Leisen-Reimer, Richardson LR)."""

from __future__ import annotations

import math

import pytest
from scipy.stats import multivariate_normal

from bsmcheck.american import (
    baw_american_price,
    bs2002_american_price,
    bvn_cdf,
    crr_american_price,
    leisen_reimer_american_price,
    richardson_lr_american_price,
)
from bsmcheck.pricing import stabilized_bsm_price


@pytest.mark.parametrize(
    "a,b,rho",
    [
        (0.0, 0.0, 0.0),
        (-1.5, 0.7, 0.6),
        (1.2, -0.3, -0.786151),
        (0.5, 0.5, 0.98),
        (-2.0, -1.5, -0.96),
        (2.5, -1.0, 0.995),
    ],
)
def test_bvn_cdf_matches_scipy(a: float, b: float, rho: float) -> None:
    got = bvn_cdf(a, b, rho)
    ref = float(multivariate_normal.cdf([a, b], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]))
    assert abs(got - ref) < 1e-12


def test_american_call_no_dividend_equals_european() -> None:
    """When q=0 and r>=0, an American call is never exercised early."""
    S, K, T, r, q, sigma = 105.0, 100.0, 1.5, 0.05, 0.0, 0.25
    eu = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=True)
    assert abs(baw_american_price(S, K, T, r, q, sigma, True) - eu) < 1e-12
    assert abs(bs2002_american_price(S, K, T, r, q, sigma, True) - eu) < 1e-12
    assert abs(leisen_reimer_american_price(S, K, T, r, q, sigma, True, 501) - eu) < 1e-5


def test_american_put_call_symmetry() -> None:
    """Exact McDonald-Schroder put-call symmetry: P_am(S, K, T, r, q, sig) = C_am(K, S, T, q, r, sig)."""
    S, K, T, r, q, sigma = 95.0, 100.0, 1.2, 0.06, 0.02, 0.30
    p_bs = bs2002_american_price(S, K, T, r, q, sigma, is_call=False)
    c_bs = bs2002_american_price(K, S, T, q, r, sigma, is_call=True)
    assert abs(p_bs - c_bs) < 1e-12

    p_lr = leisen_reimer_american_price(S, K, T, r, q, sigma, is_call=False, steps=401)
    c_lr = leisen_reimer_american_price(K, S, T, q, r, sigma, is_call=True, steps=401)
    assert abs(p_lr - c_lr) < 1e-4


def test_american_models_against_richardson_reference() -> None:
    """Verify BAW, BS2002, CRR-500, and LR-501 agree closely with Richardson LR benchmark."""
    cases = [
        (100.0, 100.0, 1.0, 0.05, 0.0, 0.25, False),
        (80.0, 100.0, 1.0, 0.08, 0.0, 0.20, False),
        (42.0, 40.0, 0.75, 0.04, 0.08, 0.35, True),
        (120.0, 100.0, 1.5, 0.03, 0.07, 0.25, True),
    ]
    for S, K, T, r, q, sigma, is_call in cases:
        ref = richardson_lr_american_price(S, K, T, r, q, sigma, is_call, 1001, 2001)
        eu = stabilized_bsm_price(S, K, T, r, q, sigma, is_call)
        intrinsic = max(S - K, 0.0) if is_call else max(K - S, 0.0)
        assert ref >= eu - 1e-7
        assert ref >= intrinsic - 1e-12

        baw = baw_american_price(S, K, T, r, q, sigma, is_call)
        bs02 = bs2002_american_price(S, K, T, r, q, sigma, is_call)
        crr500 = crr_american_price(S, K, T, r, q, sigma, is_call, 500)
        lr501 = leisen_reimer_american_price(S, K, T, r, q, sigma, is_call, 501)

        assert abs(baw - ref) / K < 25e-4  # within 25 bps
        assert abs(bs02 - ref) / K < 10e-4  # within 10 bps
        assert bs02 <= ref + 2e-4  # BS2002 is theoretically a lower bound
        assert abs(crr500 - ref) / K < 2e-4
        assert abs(lr501 - ref) / K < 1e-4


def test_bs2002_no_overflow_high_beta() -> None:
    """High rate + low volatility creates beta > 150; BS2002 must stay finite and accurate."""
    S, K, T, r, q, sigma = 98.0, 100.0, 1.0, 0.15, 0.0, 0.04
    val = bs2002_american_price(S, K, T, r, q, sigma, is_call=False)
    ref = richardson_lr_american_price(S, K, T, r, q, sigma, is_call=False, n_coarse=501, n_fine=1001)
    assert math.isfinite(val)
    assert abs(val - ref) / K < 10e-4


@pytest.mark.parametrize("a,b,rho", [(0.0, -0.5, -0.926), (0.5, 0.0, 0.926), (-2.0, 2.0, -0.99999)])
def test_bvn_cdf_high_correlation_precision(a: float, b: float, rho: float) -> None:
    """bvn_cdf must hold < 1e-13 precision across the |rho| = 0.925 transition and extreme |rho|."""
    got = bvn_cdf(a, b, rho)
    ref = float(multivariate_normal.cdf([a, b], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]))
    assert abs(got - ref) < 1e-13


def test_american_call_negative_rate_respects_no_arbitrage() -> None:
    """When r < 0 and q = 0, American call early exercise IS optimal and price must exceed max(EU, S-K)."""
    S, K, T, r, q, sigma = 130.0, 100.0, 2.0, -0.05, 0.0, 0.25
    eu = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=True)
    intrinsic = S - K
    assert eu < intrinsic  # negative r makes European price strictly below intrinsic

    bs02 = bs2002_american_price(S, K, T, r, q, sigma, is_call=True)
    baw = baw_american_price(S, K, T, r, q, sigma, is_call=True)
    crr = crr_american_price(S, K, T, r, q, sigma, is_call=True, steps=500)
    assert bs02 >= intrinsic
    assert bs02 > intrinsic + 0.5  # must capture substantial early-exercise value, not collapse to EU
    assert bs02 <= crr + 1e-2
    assert baw >= max(eu, intrinsic)


def test_baw_and_bs2002_negative_r_and_q_never_below_european() -> None:
    """Even when r < 0 and q < 0, American pricers must stay finite and >= max(EU, intrinsic)."""
    S, K, T, r, q, sigma = 130.0, 100.0, 2.0, -0.10, -0.10, 0.25
    eu = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=True)
    baw = baw_american_price(S, K, T, r, q, sigma, is_call=True)
    bs02 = bs2002_american_price(S, K, T, r, q, sigma, is_call=True)
    assert math.isfinite(baw) and baw >= max(eu, S - K) - 1e-12
    assert math.isfinite(bs02) and bs02 >= max(eu, S - K) - 1e-12


def test_bs2002_negative_drift_boundary_no_crash_or_collapse() -> None:
    """BS2002 must not crash or drop early-exercise value when b*tau + 2*sigma*sqrt(tau) <= 0."""
    # Previously raised ValueError: math domain error
    p1 = bs2002_american_price(130.0, 100.0, 0.25, 0.05, 0.0, 0.01, is_call=False)
    p2 = bs2002_american_price(80.0, 100.0, 2.0, 0.05, 0.20, 0.10, is_call=True)
    assert math.isfinite(p1) and p1 >= 0.0
    assert math.isfinite(p2) and p2 >= 0.0

    # Previously collapsed to European price (0.0044) instead of ~0.456
    p3 = bs2002_american_price(100.0, 100.0, 2.0, 0.10, 0.0, 0.05, is_call=False)
    crr3 = crr_american_price(100.0, 100.0, 2.0, 0.10, 0.0, 0.05, is_call=False, steps=500)
    assert abs(p3 - crr3) / 100.0 < 5e-4


def test_leisen_reimer_extreme_deep_moneyness_falls_back_without_zero_division() -> None:
    """Leisen-Reimer must fall back to CRR before dividing by saturated p == 0 or p == 1."""
    v_otm = leisen_reimer_american_price(100.0, 1000.0, 0.001, 0.05, 0.0, 0.05, True, steps=101)
    v_itm = leisen_reimer_american_price(1000.0, 100.0, 0.001, 0.05, 0.0, 0.05, True, steps=101)
    assert math.isfinite(v_otm) and v_otm >= 0.0
    assert math.isfinite(v_itm) and abs(v_itm - 900.0) < 0.1


def test_baw_put_negative_r_and_q_respects_no_arbitrage_upper_bound() -> None:
    """BAW puts with r < 0, q < 0 must never exceed the strict upper bound K * exp(-r * T)."""
    for S, K, T, r, q, sig in (
        (80.0, 100.0, 2.0, -0.15, -0.02, 1.5),
        (80.0, 100.0, 20.0, -0.05, -0.10, 1.5),
    ):
        val = baw_american_price(S, K, T, r, q, sig, is_call=False)
        eu = stabilized_bsm_price(S, K, T, r, q, sig, is_call=False)
        upper = max(K, K * math.exp(-r * T))
        assert math.isfinite(val)
        assert max(eu, K - S) - 1e-12 <= val <= upper + 1e-12


def test_american_zero_vol_satisfies_am_ge_eu_and_rejects_negative_t_sigma() -> None:
    """At sigma == 0, T > 0, American price must satisfy V_am >= V_eu; negative T or sigma raises ValueError."""
    eu = stabilized_bsm_price(100.0, 100.0, 1.0, 0.10, 0.0, 0.0, True)
    for fn in (
        baw_american_price,
        bs2002_american_price,
        crr_american_price,
        leisen_reimer_american_price,
        richardson_lr_american_price,
    ):
        val = fn(100.0, 100.0, 1.0, 0.10, 0.0, 0.0, True)
        assert abs(val - eu) < 1e-12
        with pytest.raises(ValueError):
            fn(100.0, 100.0, -1.0, 0.05, 0.0, 0.2, True)
        with pytest.raises(ValueError):
            fn(100.0, 100.0, 1.0, 0.05, 0.0, -0.2, True)
        with pytest.raises(ValueError):
            fn(math.nan, 100.0, 1.0, 0.05, 0.0, 0.2, True)
        with pytest.raises(ValueError):
            fn(True, 100.0, 1.0, 0.05, 0.0, 0.2, True)


def test_binomial_calls_do_not_overflow_at_extreme_sigma_sqrt_t_steps() -> None:
    """CRR and Leisen-Reimer calls must not overflow to inf when sigma*sqrt(T*steps) > 709."""
    v_crr = crr_american_price(100.0, 100.0, 50.0, 0.05, 0.0, 5.0, True, steps=500)
    v_lr = leisen_reimer_american_price(100.0, 100.0, 50.0, 0.05, 0.0, 5.0, True, steps=501)
    assert math.isfinite(v_crr) and abs(v_crr - 100.0) < 1e-6
    assert math.isfinite(v_lr) and abs(v_lr - 100.0) < 1e-6


def test_bvn_cdf_rejects_nan_and_out_of_range_rho() -> None:
    """bvn_cdf must reject NaN inputs, bool inputs, and |rho| > 1, and stay finite on extreme finite args."""
    for bad_args in (
        (0.0, 0.0, math.nan),
        (0.0, 0.0, 1.5),
        (0.0, 0.0, -1.5),
        (0.0, 0.0, math.inf),
        (-math.inf, math.nan, 0.5),
        (True, 0.0, 0.5),
    ):
        with pytest.raises(ValueError):
            bvn_cdf(*bad_args)
    assert bvn_cdf(1e200, 1e200, 0.5) == 1.0
    assert bvn_cdf(-1e200, 1e200, 0.5) == 0.0


def test_bs2002_baw_and_zero_vol_extreme_scale_and_rate_guards() -> None:
    """BS2002 huge/tiny K, BAW extreme negative r*T, and zero-vol tiny r*K must stay finite without crashing."""
    # B4: BS2002 dimensionless h avoids K*K overflow/underflow for K = 1e200 and 1e-200
    for is_call in (True, False):
        v_hi = bs2002_american_price(1e200, 1e200, 1.0, 0.05, 0.02, 0.2, is_call=is_call)
        v_lo = bs2002_american_price(1e-200, 1e-200, 1.0, 0.05, 0.02, 0.2, is_call=is_call)
        assert math.isfinite(v_hi) and v_hi > 0.0
        assert math.isfinite(v_lo) and v_lo > 0.0

    # M1: zero-vol interior optimum t* avoids r*K underflow to 0.0
    v_z = baw_american_price(1e-100, 1e-250, 1.0, 1e-100, 2e-100, 0.0, is_call=True)
    assert math.isfinite(v_z) and v_z >= 0.0

    # M4: BAW extreme negative r*T avoids math.expm1(-r*T) OverflowError
    v_nr = baw_american_price(100.0, 100.0, 10.0, -100.0, 0.0, 0.2, is_call=True)
    assert math.isfinite(v_nr) and v_nr >= 0.0
