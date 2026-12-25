"""Tests for analytical, finite-difference, and complex-step float64 Greeks."""

from __future__ import annotations

import pytest

from bsmcheck.greeks import (
    analytical_bsm_greeks,
    complex_step_bsm_greeks,
    fd_bsm_greeks,
)
from bsmcheck.oracle import oracle_bsm_greeks
from bsmcheck.stats import relative_error_mp


@pytest.mark.parametrize("is_call", [True, False])
def test_analytical_and_complex_step_match_oracle(is_call: bool) -> None:
    S, K, T, r, q, sigma = 100.0, 105.0, 0.5, 0.04, 0.01, 0.25
    exact = oracle_bsm_greeks(S, K, T, r, q, sigma, is_call=is_call)
    ana = analytical_bsm_greeks(S, K, T, r, q, sigma, is_call=is_call)
    cs = complex_step_bsm_greeks(S, K, T, r, q, sigma, is_call=is_call, rel_h=1e-12)

    for key in ("delta", "gamma", "vega", "theta", "rho", "vanna", "volga", "charm", "speed", "zomma"):
        assert relative_error_mp(ana[key], exact[key]) < 1e-13, f"Analytical {key} inaccurate"

    for key in ("delta", "gamma", "vega", "theta", "rho", "vanna", "volga"):
        assert relative_error_mp(cs[key], exact[key]) < 1e-13, f"Complex-step {key} inaccurate at h=1e-12"


def test_fd_breaks_while_complex_step_holds_at_tiny_h() -> None:
    """Near ATM pin (T=10 min), tiny h=1e-11 destroys FD Gamma/Vanna/Volga while complex-step holds."""
    S, K, T, r, q, sigma = 100.0, 100.0, 10.0 / 525600.0, 0.05, 0.01, 0.20
    exact = oracle_bsm_greeks(S, K, T, r, q, sigma, is_call=True)
    fd_tiny = fd_bsm_greeks(S, K, T, r, q, sigma, is_call=True, rel_h=1e-11)
    cs_tiny = complex_step_bsm_greeks(S, K, T, r, q, sigma, is_call=True, rel_h=1e-11)

    # Central FD Gamma at h=1e-11 loses essentially all precision (> 50% error)
    assert relative_error_mp(fd_tiny["gamma"], exact["gamma"]) > 0.5
    # Pure price-only 2nd-order complex step ALSO suffers cancellation at h=1e-11
    assert relative_error_mp(cs_tiny["gamma_price_cs"], exact["gamma"]) > 0.5
    # Complex-step on analytic 1st derivatives holds machine precision
    assert relative_error_mp(cs_tiny["gamma"], exact["gamma"]) < 1e-12
    assert relative_error_mp(cs_tiny["vanna"], exact["vanna"]) < 1e-12
    assert relative_error_mp(cs_tiny["volga"], exact["volga"]) < 1e-11


def test_complex_step_2nd_order_stable_near_atm_tiny_vol() -> None:
    """Complex-step Gamma/Vanna/Volga must retain ~14+ digits even when S ~ K and sigma*sqrt(T) = 1e-6."""
    S, K, T, r, q, sigma = 100.0, 100.0005, 1e-8, 0.05, 0.01, 0.01
    exact = oracle_bsm_greeks(S, K, T, r, q, sigma, is_call=True, dps=130)
    cs = complex_step_bsm_greeks(S, K, T, r, q, sigma, is_call=True, rel_h=1e-14)
    assert relative_error_mp(cs["gamma"], exact["gamma"]) < 1e-13
    assert relative_error_mp(cs["vanna"], exact["vanna"]) < 1e-13
    assert relative_error_mp(cs["volga"], exact["volga"]) < 1e-13


def test_complex_step_1st_order_cancellation_free_tiny_vol_sqrt_t() -> None:
    """Holomorphic OTM complex_bsm_price eliminates cancellation on 1st-order Greeks when sigma*sqrt(T) = 1e-14."""
    args = (100.0, 100.0 + 5e-12, 1e-20, 0.05, 0.01, 1e-4)
    for is_call in (True, False):
        exact = oracle_bsm_greeks(*args, is_call=is_call, dps=150)
        cs = complex_step_bsm_greeks(*args, is_call=is_call, rel_h=1e-20)
        for key in ("delta", "vega", "theta", "rho", "gamma", "vanna", "volga"):
            assert relative_error_mp(cs[key], exact[key]) < 1e-11, f"CS {key} (call={is_call}) inaccurate"


def test_analytical_theta_no_cancellation_and_deep_wing_no_premature_underflow() -> None:
    """Analytical theta avoids r==q cancellation and deep-wing large-S Vega avoids premature pdf underflow."""
    ana = analytical_bsm_greeks(100.0, 100.0, 1.0, 0.05, 0.05, 1e-12, True)
    ora = oracle_bsm_greeks(100.0, 100.0, 1.0, 0.05, 0.05, 1e-12, True, dps=150)
    assert relative_error_mp(ana["theta"], ora["theta"]) < 1e-13

    # |d1| ~ 40 where norm.pdf(d1) underflows float64, yet S * phi(d1) is normal float64
    import math

    S_big = 1e100
    K_big = S_big * math.exp(20.0)
    ana_w = analytical_bsm_greeks(S_big, K_big, 0.25, 0.0, 0.0, 1.0, True)
    ora_w = oracle_bsm_greeks(S_big, K_big, 0.25, 0.0, 0.0, 1.0, True, dps=150)
    assert ana_w["vega"] > 0.0
    assert relative_error_mp(ana_w["vega"], ora_w["vega"]) < 1e-12


def test_complex_step_macroscopic_bump_does_not_raise_overflow() -> None:
    """Sweeping large rel_h (e.g., 0.1) near expiry must not crash with cmath.exp OverflowError."""
    res = complex_step_bsm_greeks(100.0, 100.0, 10.0 / 525600.0, 0.05, 0.01, 0.20, is_call=True, rel_h=0.1)
    assert "delta" in res and "gamma" in res


def test_complex_step_large_delta_and_extreme_rate_overflow_guards() -> None:
    """_erfcx_diff_complex large-delta guard, complex_bsm_price large-x intrinsic, and analytical_bsm_greeks extreme q*T."""
    import math

    # B2: large delta = sqrt(2)*t in h == t regime must retain ~15 digits (not 1e-8 quadrature error)
    K_ext = 100.0 * math.exp(200.0)
    cs = complex_step_bsm_greeks(100.0, K_ext, 1.0, 0.0, 0.0, 20.0, is_call=True, rel_h=1e-11)
    ora = oracle_bsm_greeks(100.0, K_ext, 1.0, 0.0, 0.0, 20.0, is_call=True)
    assert relative_error_mp(cs["price"], ora["price"]) < 1e-13
    assert relative_error_mp(cs["delta"], ora["delta"]) < 1e-13

    # M3: complex_bsm_price with large positive x must not overflow _expm1_complex
    from bsmcheck.greeks import complex_bsm_price

    cp = complex_bsm_price(100.0, 100.0, 10.0, 100.0, 0.0, 0.2, is_call=True)
    assert math.isfinite(cp.real) and abs(cp.real - 100.0) < 1e-12

    # B5: analytical_bsm_greeks with q*T < -700 must not raise OverflowError before its own guard
    ag = analytical_bsm_greeks(100.0, 100.0, 10.0, 0.05, -100.0, 0.2, is_call=True)
    assert math.isinf(ag["delta"]) and math.isfinite(ag["gamma"])


def test_greeks_reject_invalid_inputs() -> None:
    """All Greeks functions must reject negative, zero, NaN, Inf, bool inputs, and invalid rel_h."""
    import math

    for fn in (analytical_bsm_greeks, fd_bsm_greeks, complex_step_bsm_greeks):
        for bad_args in (
            (-10.0, 100.0, 1.0, 0.05, 0.01, 0.2),
            (100.0, 100.0, 0.0, 0.05, 0.01, 0.2),
            (100.0, 100.0, 1.0, 0.05, 0.01, -0.2),
            (math.nan, 100.0, 1.0, 0.05, 0.01, 0.2),
            (100.0, 100.0, 1.0, 0.05, math.inf, 0.2),
            (True, 100.0, 1.0, 0.05, 0.01, 0.2),
        ):
            with pytest.raises(ValueError):
                fn(*bad_args)

    with pytest.raises(ValueError):
        fd_bsm_greeks(100.0, 100.0, 1.0, 0.05, 0.01, 0.2, rel_h=0.0)
    with pytest.raises(ValueError):
        fd_bsm_greeks(100.0, 100.0, 1.0, 0.05, 0.01, 0.2, rel_h=1.0)
    with pytest.raises(ValueError):
        complex_step_bsm_greeks(100.0, 100.0, 1.0, 0.05, 0.01, 0.2, rel_h=-1e-8)
