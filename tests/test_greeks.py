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
