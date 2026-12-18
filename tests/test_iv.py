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
