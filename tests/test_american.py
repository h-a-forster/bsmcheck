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
