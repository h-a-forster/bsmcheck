"""Tests for all four float64 implied volatility solvers."""

from __future__ import annotations

import pytest

from bsmcheck.iv import (
    iv_brentq,
    iv_halley_rational,
    iv_log_halley_branch,
    iv_newton_naive,
)
from bsmcheck.oracle import oracle_black76_price, oracle_bsm_price


@pytest.mark.parametrize(
    "S,K,T,r,q,sigma,is_call,model",
    [
        (100.0, 100.0, 1.0, 0.05, 0.01, 0.20, True, "bsm"),
        (100.0, 105.0, 0.5, 0.03, 0.01, 0.25, False, "bsm"),
        (100.0, 80.0, 0.25, 0.02, 0.0, 0.35, False, "black76"),
        (100.0, 140.0, 2.0, -0.02, 0.01, 1.50, True, "bsm"),
    ],
)
def test_all_iv_solvers_agree_on_normal_contracts(
    S: float, K: float, T: float, r: float, q: float, sigma: float, is_call: bool, model: str
) -> None:
    price = float(
        oracle_bsm_price(S, K, T, r, q, sigma, is_call)
        if model == "bsm"
        else oracle_black76_price(S, K, T, r, sigma, is_call)
    )
    for solver in (iv_newton_naive, iv_brentq, iv_halley_rational, iv_log_halley_branch):
        res = solver(price, S, K, T, r, q, is_call=is_call, model=model)
        assert res.converged, f"{solver.__name__} failed: {res}"
        assert abs(res.iv - sigma) / sigma < 1e-10, f"{solver.__name__} err={abs(res.iv - sigma)}"


def test_log_halley_branch_solves_deep_otm_where_naive_newton_fails() -> None:
    """In deep OTM wings (|d| ~ 12), naive Newton hits zero-vega underflow while log-Halley succeeds."""
    S, K, T, r, q, sigma = 100.0, 700.0, 0.25, 0.02, 0.0, 0.30
    price = float(oracle_bsm_price(S, K, T, r, q, sigma, is_call=True))
    assert price > 0.0

    res_naive = iv_newton_naive(price, S, K, T, r, q, is_call=True)
    res_log = iv_log_halley_branch(price, S, K, T, r, q, is_call=True)

    assert not res_naive.converged
    assert res_log.converged
    assert abs(res_log.iv - sigma) / sigma < 1e-12
    assert res_log.iterations <= 10


def test_iv_solvers_reject_out_of_bounds() -> None:
    for solver in (iv_newton_naive, iv_brentq, iv_halley_rational, iv_log_halley_branch):
        res = solver(-1.0, 100.0, 100.0, 1.0, 0.05, 0.0, True)
        assert not res.converged
        res2 = solver(150.0, 100.0, 100.0, 1.0, 0.05, 0.0, True)
        assert not res2.converged


def test_iv_solvers_reject_invalid_model_and_nonfinite() -> None:
    """All IV solvers must reject unknown model names and NaN/Inf inputs cleanly."""
    import math

    for solver in (iv_newton_naive, iv_brentq, iv_halley_rational, iv_log_halley_branch):
        res_bad_model = solver(10.0, 100.0, 100.0, 1.0, 0.05, 0.0, True, model="invalid")  # type: ignore[arg-type]
        assert not res_bad_model.converged
        assert math.isnan(res_bad_model.iv)
        for bad_args in (
            (10.0, math.nan, 100.0, 1.0, 0.05, 0.0),
            (10.0, 100.0, 100.0, 1.0, math.inf, 0.0),
            (10.0, 100.0, 100.0, 1.0, 0.05, math.nan),
        ):
            res_nan = solver(*bad_args, is_call=True)
            assert not res_nan.converged
            assert res_nan.iterations == 0


def test_log_halley_branch_solves_subnormal_and_upper_1ulp() -> None:
    """iv_log_halley_branch must handle subnormal OTM prices (5e-324) and upper - 1 ULP without error."""
    import math

    from bsmcheck.oracle import oracle_implied_vol

    # Subnormal OTM call price where beta_target underflows float64 if computed linearly
    res_sub = iv_log_halley_branch(5e-324, 60.0, 100.0, 0.5, 0.04, 0.01, is_call=True)
    ref_sub = float(oracle_implied_vol(5e-324, 60.0, 100.0, 0.5, 0.04, 0.01, is_call=True))
    assert res_sub.converged, f"Subnormal solve failed: {res_sub}"
    assert abs(res_sub.iv - ref_sub) / ref_sub < 1e-12

    # Representable subnormal ATM call price (S=K=0.01 => sigma ~ 1.25e-321, finite in float64)
    res_atm = iv_log_halley_branch(5e-324, 0.01, 0.01, 1.0, 0.0, 0.0, is_call=True)
    ref_atm = float(oracle_implied_vol(5e-324, 0.01, 0.01, 1.0, 0.0, 0.0, is_call=True))
    assert res_atm.converged, f"ATM subnormal solve failed: {res_atm}"
    assert abs(res_atm.iv - ref_atm) / ref_atm < 1e-12

    # Unrepresentable ATM IV (< float64 min subnormal) must report non-converged cleanly (not reason='ok')
    res_under = iv_log_halley_branch(5e-324, 100.0, 100.0, 1.0, 0.0, 0.0, is_call=True)
    assert not res_under.converged
    assert math.isnan(res_under.iv)
    assert res_under.reason == "iv_underflow"

    # Price near upper bound (upper * (1 - 1e-12) and upper - 1 ULP)
    for S, K, T, r, q, is_call in (
        (150.0, 100.0, 0.5, 0.04, 0.01, True),
        (60.0, 100.0, 0.5, 0.04, 0.01, True),
        (100.0, 100.0, 1.0, -0.05, 0.0, False),
    ):
        upper = S * math.exp(-q * T) if is_call else K * math.exp(-r * T)
        p_close = upper * (1.0 - 1e-12)
        res_c = iv_log_halley_branch(p_close, S, K, T, r, q, is_call=is_call)
        ref_c = float(oracle_implied_vol(p_close, S, K, T, r, q, is_call=is_call))
        assert res_c.converged, f"Upper*(1-1e-12) failed for {(S, K, T, r, q, is_call)}: {res_c}"
        # Float64 rounding of upper (~1e-16) induces ~1e-4 gap uncertainty -> ~2e-6 IV floor at eps=1e-12
        assert abs(res_c.iv - ref_c) / ref_c < 1e-5

        p_near = math.nextafter(upper, -math.inf)
        res_u = iv_log_halley_branch(p_near, S, K, T, r, q, is_call=is_call)
        ref_u = float(oracle_implied_vol(p_near, S, K, T, r, q, is_call=is_call))
        assert res_u.converged, f"Upper-1ULP failed for {(S, K, T, r, q, is_call)}: {res_u}"
        # At 1 ULP from upper bound, up to 0.5 ULP rounding in upper causes up to ~3% IV sensitivity
        assert abs(res_u.iv - ref_u) / ref_u < 0.05


def test_halley_rational_no_silent_wrong_root_on_subnormal() -> None:
    """iv_halley_rational must never claim converged=True with a 50%-wrong root on subnormal prices."""
    from bsmcheck.oracle import oracle_implied_vol

    for p_sub in (1e-315, 1e-320):
        res = iv_halley_rational(p_sub, 100.0, 150.0, 0.5, 0.03, 0.0, is_call=True)
        if res.converged:
            ref = float(oracle_implied_vol(p_sub, 100.0, 150.0, 0.5, 0.03, 0.0, is_call=True))
            # Linear-space beta_target at 1e-320 has only ~4-bit subnormal quantization (~3.6e-6 IV floor)
            assert abs(res.iv - ref) / ref < 1e-4, f"Silent wrong root: got {res.iv}, ref {ref}"
