"""Tests for 80+ digit mpmath reference oracle (pricing, analytical Greeks, certified IV)."""

from __future__ import annotations

import mpmath as mp
import pytest

from bsmcheck.oracle import (
    oracle_black76_greeks,
    oracle_black76_price,
    oracle_bsm_greeks,
    oracle_bsm_price,
    oracle_implied_vol,
)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("r,q", [(0.04, 0.015), (-0.02, 0.03)])
def test_bsm_analytical_greeks_vs_80digit_diff(is_call: bool, r: float, q: float) -> None:
    """Verify all 10 analytical BSM Greeks match high-precision numerical differentiation to < 1e-40."""
    dps = 150
    with mp.workdps(dps):
        S = mp.mpf("100")
        K = mp.mpf("105")
        T = mp.mpf("0.75")
        r_m = mp.mpf(str(r))
        q_m = mp.mpf(str(q))
        sig = mp.mpf("0.28")

        g = oracle_bsm_greeks(S, K, T, r_m, q_m, sig, is_call=is_call, dps=dps)

        def p(s=S, k=K, t=T, rr=r_m, qq=q_m, v=sig):
            return oracle_bsm_price(s, k, t, rr, qq, v, is_call=is_call, dps=dps)

        h = mp.mpf("1e-45")
        h2 = mp.mpf("1e-25")

        delta_num = (p(s=S + h) - p(s=S - h)) / (2 * h)
        gamma_num = (p(s=S + h2) - 2 * p() + p(s=S - h2)) / (h2 * h2)
        vega_num = (p(v=sig + h) - p(v=sig - h)) / (2 * h)
        theta_num = -(p(t=T + h) - p(t=T - h)) / (2 * h)
        rho_num = (p(rr=r_m + h) - p(rr=r_m - h)) / (2 * h)

        # Mixed / higher-order via differentiating analytical lower-order Greeks at 150 dps
        g_sp = oracle_bsm_greeks(S + h, K, T, r_m, q_m, sig, is_call=is_call, dps=dps)
        g_sm = oracle_bsm_greeks(S - h, K, T, r_m, q_m, sig, is_call=is_call, dps=dps)
        g_vp = oracle_bsm_greeks(S, K, T, r_m, q_m, sig + h, is_call=is_call, dps=dps)
        g_vm = oracle_bsm_greeks(S, K, T, r_m, q_m, sig - h, is_call=is_call, dps=dps)
        g_tp = oracle_bsm_greeks(S, K, T + h, r_m, q_m, sig, is_call=is_call, dps=dps)
        g_tm = oracle_bsm_greeks(S, K, T - h, r_m, q_m, sig, is_call=is_call, dps=dps)

        vanna_num = (g_vp["delta"] - g_vm["delta"]) / (2 * h)
        volga_num = (g_vp["vega"] - g_vm["vega"]) / (2 * h)
        charm_num = -(g_tp["delta"] - g_tm["delta"]) / (2 * h)
        speed_num = (g_sp["gamma"] - g_sm["gamma"]) / (2 * h)
        zomma_num = (g_vp["gamma"] - g_vm["gamma"]) / (2 * h)

        checks = {
            "delta": delta_num,
            "gamma": gamma_num,
            "vega": vega_num,
            "theta": theta_num,
            "rho": rho_num,
            "vanna": vanna_num,
            "volga": volga_num,
            "charm": charm_num,
            "speed": speed_num,
            "zomma": zomma_num,
        }
        for name, ref in checks.items():
            rel_err = abs(g[name] - ref) / max(abs(ref), mp.mpf("1e-50"))
            assert rel_err < mp.mpf("1e-40"), f"BSM {name} mismatch: rel_err={mp.nstr(rel_err, 6)}"


@pytest.mark.parametrize("is_call", [True, False])
def test_black76_analytical_greeks_vs_80digit_diff(is_call: bool) -> None:
    """Verify all 10 analytical Black-76 Greeks match 80-digit differentiation to < 1e-40."""
    dps = 150
    with mp.workdps(dps):
        F = mp.mpf("100")
        K = mp.mpf("92")
        T = mp.mpf("0.5")
        r = mp.mpf("0.035")
        sig = mp.mpf("0.32")

        g = oracle_black76_greeks(F, K, T, r, sig, is_call=is_call, dps=dps)

        def p(f=F, t=T, rr=r, v=sig):
            return oracle_black76_price(f, K, t, rr, v, is_call=is_call, dps=dps)

        h = mp.mpf("1e-45")
        h2 = mp.mpf("1e-25")

        delta_num = (p(f=F + h) - p(f=F - h)) / (2 * h)
        gamma_num = (p(f=F + h2) - 2 * p() + p(f=F - h2)) / (h2 * h2)
        vega_num = (p(v=sig + h) - p(v=sig - h)) / (2 * h)
        theta_num = -(p(t=T + h) - p(t=T - h)) / (2 * h)
        rho_num = (p(rr=r + h) - p(rr=r - h)) / (2 * h)

        g_fp = oracle_black76_greeks(F + h, K, T, r, sig, is_call=is_call, dps=dps)
        g_fm = oracle_black76_greeks(F - h, K, T, r, sig, is_call=is_call, dps=dps)
        g_vp = oracle_black76_greeks(F, K, T, r, sig + h, is_call=is_call, dps=dps)
        g_vm = oracle_black76_greeks(F, K, T, r, sig - h, is_call=is_call, dps=dps)
        g_tp = oracle_black76_greeks(F, K, T + h, r, sig, is_call=is_call, dps=dps)
        g_tm = oracle_black76_greeks(F, K, T - h, r, sig, is_call=is_call, dps=dps)

        checks = {
            "delta": delta_num,
            "gamma": gamma_num,
            "vega": vega_num,
            "theta": theta_num,
            "rho": rho_num,
            "vanna": (g_vp["delta"] - g_vm["delta"]) / (2 * h),
            "volga": (g_vp["vega"] - g_vm["vega"]) / (2 * h),
            "charm": -(g_tp["delta"] - g_tm["delta"]) / (2 * h),
            "speed": (g_fp["gamma"] - g_fm["gamma"]) / (2 * h),
            "zomma": (g_vp["gamma"] - g_vm["gamma"]) / (2 * h),
        }
        for name, ref in checks.items():
            rel_err = abs(g[name] - ref) / max(abs(ref), mp.mpf("1e-50"))
            assert rel_err < mp.mpf("1e-40"), f"Black-76 {name} mismatch: rel_err={mp.nstr(rel_err, 6)}"


def test_oracle_put_call_parity_and_iv_precision() -> None:
    """Verify exact put-call parity (< 1e-90) and oracle IV recovery (< 1e-50)."""
    dps = 110
    with mp.workdps(dps):
        cases = [
            ("100", "105", "0.5", "0.03", "0.01", "0.25", True, "bsm"),
            ("100", "450", "0.25", "0.02", "0.0", "0.30", True, "bsm"),
            ("100", "100", "0.0001", "-0.03", "0.02", "0.05", False, "bsm"),
            ("100", "300", "0.05", "0.02", "0.0", "0.20", True, "black76"),
            ("100", "120", "2.0", "-0.04", "0.0", "4.5", False, "black76"),
        ]
        for S, K, T, r, q, sig, is_call, model in cases:
            if model == "bsm":
                c = oracle_bsm_price(S, K, T, r, q, sig, True, dps=dps)
                p = oracle_bsm_price(S, K, T, r, q, sig, False, dps=dps)
                lhs = c - p
                rhs = mp.mpf(S) * mp.exp(-mp.mpf(q) * mp.mpf(T)) - mp.mpf(K) * mp.exp(-mp.mpf(r) * mp.mpf(T))
                assert abs(lhs - rhs) < mp.mpf("1e-90")
                target = c if is_call else p
            else:
                c = oracle_black76_price(S, K, T, r, sig, True, dps=dps)
                p = oracle_black76_price(S, K, T, r, sig, False, dps=dps)
                lhs = c - p
                rhs = mp.exp(-mp.mpf(r) * mp.mpf(T)) * (mp.mpf(S) - mp.mpf(K))
                assert abs(lhs - rhs) < mp.mpf("1e-90")
                target = c if is_call else p

            iv = oracle_implied_vol(target, S, K, T, r, q, is_call=is_call, model=model, dps=dps)
            rel_iv_err = abs(iv - mp.mpf(sig)) / mp.mpf(sig)
            assert rel_iv_err < mp.mpf("1e-50"), f"IV err too large: {mp.nstr(rel_iv_err, 6)}"


def test_oracle_iv_rejects_arbitrage_violation() -> None:
    with pytest.raises(ValueError):
        oracle_implied_vol(0.0, 100.0, 100.0, 1.0, 0.05, 0.0, True)
    with pytest.raises(ValueError):
        oracle_implied_vol(105.0, 100.0, 100.0, 1.0, 0.05, 0.0, True)


def test_oracle_iv_handles_tiny_atm_prices() -> None:
    """Oracle IV must bracket and solve ultra-tiny valid ATM prices (down to subnormal float64)."""
    for p_tiny in (1e-300, 5e-324):
        iv = oracle_implied_vol(p_tiny, 100.0, 100.0, 1.0, 0.0, 0.0, is_call=True, dps=110)
        p_re = oracle_bsm_price(100.0, 100.0, 1.0, 0.0, 0.0, iv, is_call=True, dps=110)
        rel_err = abs(p_re - mp.mpf(p_tiny)) / mp.mpf(p_tiny)
        assert rel_err < mp.mpf("1e-50")


def test_oracle_rejects_nonfinite_bool_and_nonbool_is_call() -> None:
    """Oracle entrypoints must reject NaN, Inf, bool numeric args, and non-bool is_call."""
    for bad in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            oracle_black76_price(bad, 100.0, 1.0, 0.05, 0.2)
        with pytest.raises(ValueError):
            oracle_bsm_price(100.0, 100.0, bad, 0.05, 0.0, 0.2)
        with pytest.raises(ValueError):
            oracle_bsm_greeks(100.0, 100.0, 1.0, bad, 0.0, 0.2)
        with pytest.raises(ValueError):
            oracle_implied_vol(bad, 100.0, 100.0, 1.0, 0.05, 0.0)
    with pytest.raises(ValueError):
        oracle_implied_vol(10.0, 100.0, 100.0, float("inf"), 0.05, 0.0)
    with pytest.raises(ValueError):
        oracle_bsm_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, is_call="false")  # type: ignore[arg-type]


def test_oracle_holds_80plus_digits_in_extreme_small_s_and_tiny_carry() -> None:
    """Dynamic precision boost preserves 80+ digits even when h=|x|/s >> 1 or (r-q)*T is tiny."""
    # Extreme tiny s where fixed dps=110 previously went negative
    ref_b76 = oracle_black76_price(100.0, 271.8281828459045, 1e-60, 0.0, 1e-30, True, dps=400)
    got_b76 = oracle_black76_price(100.0, 271.8281828459045, 1e-60, 0.0, 1e-30, True, dps=110)
    assert got_b76 > 0
    assert abs(got_b76 - ref_b76) / abs(ref_b76) < mp.mpf("1e-80")

    # Tiny carry with S == K (avoid exp/log roundtrip loss)
    ref_bsm = oracle_bsm_price(100.0, 100.0, 1e-40, 0.05, 0.0, 1e-20, True, dps=400)
    got_bsm = oracle_bsm_price(100.0, 100.0, 1e-40, 0.05, 0.0, 1e-20, True, dps=110)
    assert abs(got_bsm - ref_bsm) / abs(ref_bsm) < mp.mpf("1e-80")

    # Extreme BSM Greeks hold 80+ digits
    ref_g = oracle_bsm_greeks(100.0, 101.0, 1e-20, 0.05, 0.02, 1e-10, True, dps=300)
    got_g = oracle_bsm_greeks(100.0, 101.0, 1e-20, 0.05, 0.02, 1e-10, True, dps=110)
    for key in ("price", "delta", "gamma", "vega", "theta", "rho", "vanna", "volga"):
        assert abs(got_g[key] - ref_g[key]) / abs(ref_g[key]) < mp.mpf("1e-80"), f"Oracle {key} < 80 digits"

    # Extreme oracle_implied_vol recovery
    p_ext = oracle_black76_price(100.0, 271.8281828459045, 1e-30, 0.0, 1e-15, True, dps=400)
    iv_ext = oracle_implied_vol(p_ext, 100.0, 271.8281828459045, 1e-30, 0.0, 0.0, True, "black76", dps=110)
    assert abs(iv_ext - mp.mpf("1e-15")) / mp.mpf("1e-15") < mp.mpf("1e-80")

    # Near upper bound: distinct prices near 1 - 1e-100 must yield distinct accurate IVs
    with mp.workdps(200):
        p1 = mp.mpf("100") * (1 - mp.mpf("1e-100"))
        p2 = mp.mpf("100") * (1 - mp.mpf("1e-105"))
    iv1 = oracle_implied_vol(p1, 100, 100, 1, 0, 0, True, "black76", dps=130)
    iv2 = oracle_implied_vol(p2, 100, 100, 1, 0, 0, True, "black76", dps=130)
    assert iv2 > iv1 + mp.mpf("0.5")
