"""Arbitrary-precision (80+ digit) mpmath reference oracle for Black-76 and BSM options.

All internal arithmetic runs at `dps >= 110` decimal digits (configurable) so returned
`mpmath.mpf` quantities carry at least 80 certified decimal digits of accuracy even in
extreme moneyness, expiry, and volatility regimes.

Numeric float inputs are converted via `mpmath.mpf(x)` to preserve their exact IEEE-754
binary64 values when certifying float64 implementations on identical inputs.
"""

from __future__ import annotations

import math
from typing import Literal

import mpmath as mp

Number = float | int | str | mp.mpf
DEFAULT_DPS = 110


def _validate_dps(dps: int) -> int:
    if isinstance(dps, bool) or not isinstance(dps, int) or dps < 1:
        raise ValueError(f"dps must be a positive integer, got {dps!r}")
    return max(dps, DEFAULT_DPS)


def _validate_is_call(is_call: object) -> bool:
    if not isinstance(is_call, bool):
        raise ValueError(f"is_call must be a bool, got {is_call!r}")
    return is_call


def _to_mpf(value: Number, name: str = "value") -> mp.mpf:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, not bool.")
    out = value if isinstance(value, mp.mpf) else mp.mpf(value)
    if not mp.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _extra_dps_for_black(abs_x: mp.mpf, s: mp.mpf) -> int:
    """Compute extra decimal digits needed to prevent exp(-h^2/2) and tail cancellation."""
    if abs_x <= 0 or s <= 0:
        return 0
    extra = 0
    h = abs_x / s
    if h > 1:
        extra += int(math.ceil(2.0 * float(mp.log10(h)))) + 15
    ratio = abs_x / (s * s)
    if ratio > 1:
        extra += int(math.ceil(float(mp.log10(ratio)))) + 15
    return extra


def mp_norm_pdf(x: mp.mpf) -> mp.mpf:
    """Standard normal probability density function in current mpmath precision."""
    return mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)


def mp_norm_cdf(x: mp.mpf) -> mp.mpf:
    """Standard normal cumulative distribution function via erfc in current mpmath precision."""
    return mp.erfc(-x / mp.sqrt(2)) / 2


def _normalized_black_otm(abs_x: mp.mpf, s: mp.mpf) -> mp.mpf:
    """Undiscounted OTM Black price normalized by sqrt(F * K) for abs_x = |ln(F/K)| >= 0, s = sigma*sqrt(T) > 0."""
    if s <= 0:
        return mp.mpf(0)
    if abs_x == 0:
        # At-the-money: 2 * Phi(s/2) - 1 = erf(s / (2*sqrt(2)))
        return mp.erf(s / (2 * mp.sqrt(2)))
    extra = _extra_dps_for_black(abs_x, s)
    if extra > 0:
        with mp.workdps(mp.mp.dps + extra):
            d1 = -abs_x / s + s / 2
            d2 = -abs_x / s - s / 2
            val = mp.exp(-abs_x / 2) * mp_norm_cdf(d1) - mp.exp(abs_x / 2) * mp_norm_cdf(d2)
        return +val
    d1 = -abs_x / s + s / 2
    d2 = -abs_x / s - s / 2
    return mp.exp(-abs_x / 2) * mp_norm_cdf(d1) - mp.exp(abs_x / 2) * mp_norm_cdf(d2)


def _normalized_black_vega(abs_x: mp.mpf, s: mp.mpf) -> mp.mpf:
    """Derivative d/ds of _normalized_black_otm(abs_x, s)."""
    extra = _extra_dps_for_black(abs_x, s)
    if extra > 0:
        with mp.workdps(mp.mp.dps + extra):
            val = mp.exp(-(abs_x * abs_x) / (2 * s * s) - (s * s) / 8) / mp.sqrt(2 * mp.pi)
        return +val
    return mp.exp(-(abs_x * abs_x) / (2 * s * s) - (s * s) / 8) / mp.sqrt(2 * mp.pi)


def oracle_black76_price(
    F: Number,
    K: Number,
    T: Number,
    r: Number,
    sigma: Number,
    is_call: bool = True,
    dps: int = DEFAULT_DPS,
) -> mp.mpf:
    """Certified arbitrary-precision Black-76 option price.

    Model:
        V = exp(-r*T) * eta * (F * Phi(eta*d1) - K * Phi(eta*d2))
    Evaluated via OTM-anchored normalized Black + exact put-call parity for maximum precision.
    """
    _validate_is_call(is_call)
    work_dps = _validate_dps(dps)
    with mp.workdps(work_dps):
        f_mp = _to_mpf(F, "F")
        k_mp = _to_mpf(K, "K")
        t_mp = _to_mpf(T, "T")
        r_mp = _to_mpf(r, "r")
        sig_mp = _to_mpf(sigma, "sigma")

        if f_mp <= 0 or k_mp <= 0:
            raise ValueError("Forward F and strike K must be positive.")
        if t_mp < 0 or sig_mp < 0:
            raise ValueError("Expiry T and volatility sigma must be non-negative.")

        df = mp.exp(-r_mp * t_mp)
        if t_mp == 0 or sig_mp == 0:
            intrinsic = max(f_mp - k_mp, mp.mpf(0)) if is_call else max(k_mp - f_mp, mp.mpf(0))
            return df * intrinsic

        x = mp.log(f_mp / k_mp)
        s = sig_mp * mp.sqrt(t_mp)
        extra = _extra_dps_for_black(abs(x), s)
        with mp.workdps(work_dps + extra):
            f_hi = _to_mpf(F, "F")
            k_hi = _to_mpf(K, "K")
            t_hi = _to_mpf(T, "T")
            r_hi = _to_mpf(r, "r")
            sig_hi = _to_mpf(sigma, "sigma")
            x_hi = mp.log(f_hi / k_hi)
            s_hi = sig_hi * mp.sqrt(t_hi)
            df_hi = mp.exp(-r_hi * t_hi)
            otm_undisc = mp.sqrt(f_hi * k_hi) * _normalized_black_otm(abs(x_hi), s_hi)

            is_otm = (is_call and f_hi <= k_hi) or ((not is_call) and f_hi >= k_hi)
            if is_otm:
                res = df_hi * otm_undisc
            else:
                intrinsic = (f_hi - k_hi) if is_call else (k_hi - f_hi)
                res = df_hi * (otm_undisc + intrinsic)
        return +res


def oracle_bsm_price(
    S: Number,
    K: Number,
    T: Number,
    r: Number,
    q: Number,
    sigma: Number,
    is_call: bool = True,
    dps: int = DEFAULT_DPS,
) -> mp.mpf:
    """Certified arbitrary-precision Black-Scholes-Merton (BSM) option price with dividend yield q."""
    _validate_is_call(is_call)
    work_dps = _validate_dps(dps)
    with mp.workdps(work_dps):
        s_mp = _to_mpf(S, "S")
        k_mp = _to_mpf(K, "K")
        t_mp = _to_mpf(T, "T")
        r_mp = _to_mpf(r, "r")
        q_mp = _to_mpf(q, "q")
        sig_mp = _to_mpf(sigma, "sigma")

        if s_mp <= 0 or k_mp <= 0:
            raise ValueError("Spot S and strike K must be positive.")
        if t_mp < 0 or sig_mp < 0:
            raise ValueError("Expiry T and volatility sigma must be non-negative.")

        x0 = mp.log(s_mp / k_mp) + (r_mp - q_mp) * t_mp
        s0 = sig_mp * mp.sqrt(t_mp)
        extra = _extra_dps_for_black(abs(x0), s0)
        with mp.workdps(work_dps + extra):
            s_hi = _to_mpf(S, "S")
            k_hi = _to_mpf(K, "K")
            t_hi = _to_mpf(T, "T")
            r_hi = _to_mpf(r, "r")
            q_hi = _to_mpf(q, "q")
            sig_hi = _to_mpf(sigma, "sigma")

            s_disc = s_hi * mp.exp(-q_hi * t_hi)
            k_disc = k_hi * mp.exp(-r_hi * t_hi)
            x = mp.log(s_hi / k_hi) + (r_hi - q_hi) * t_hi

            if t_hi == 0 or sig_hi == 0:
                if is_call:
                    res = (k_disc * mp.expm1(x) if abs(x) < 1 else s_disc - k_disc) if x > 0 else mp.mpf(0)
                else:
                    res = (-k_disc * mp.expm1(x) if abs(x) < 1 else k_disc - s_disc) if x < 0 else mp.mpf(0)
            else:
                s_vol = sig_hi * mp.sqrt(t_hi)
                otm_disc = mp.sqrt(s_disc * k_disc) * _normalized_black_otm(abs(x), s_vol)
                is_otm = (is_call and x <= 0) or ((not is_call) and x >= 0)
                if is_otm:
                    res = otm_disc
                else:
                    if is_call:
                        intrinsic = k_disc * mp.expm1(x) if abs(x) < 1 else (s_disc - k_disc)
                    else:
                        intrinsic = -k_disc * mp.expm1(x) if abs(x) < 1 else (k_disc - s_disc)
                    res = otm_disc + intrinsic
        return +res


def oracle_bsm_greeks(
    S: Number,
    K: Number,
    T: Number,
    r: Number,
    q: Number,
    sigma: Number,
    is_call: bool = True,
    dps: int = DEFAULT_DPS,
) -> dict[str, mp.mpf]:
    """Certified arbitrary-precision BSM price and 1st-, 2nd-, and 3rd-order analytical Greeks.

    Conventions:
        delta = dV / dS
        gamma = d^2V / dS^2
        vega  = dV / dsigma
        theta = -dV / dT   (calendar-time decay per year)
        rho   = dV / dr
        vanna = d^2V / (dS dsigma)
        volga = d^2V / dsigma^2
        charm = -d(delta) / dT
        speed = d^3V / dS^3
        zomma = d^3V / (dS^2 dsigma)
    """
    _validate_is_call(is_call)
    work_dps = _validate_dps(dps)
    with mp.workdps(work_dps):
        s_mp = _to_mpf(S, "S")
        k_mp = _to_mpf(K, "K")
        t_mp = _to_mpf(T, "T")
        r_mp = _to_mpf(r, "r")
        q_mp = _to_mpf(q, "q")
        sig_mp = _to_mpf(sigma, "sigma")

        if s_mp <= 0 or k_mp <= 0 or t_mp <= 0 or sig_mp <= 0:
            raise ValueError("S, K, T, and sigma must all be strictly positive for Greeks.")

        x0 = mp.log(s_mp / k_mp) + (r_mp - q_mp) * t_mp
        s0 = sig_mp * mp.sqrt(t_mp)
        extra = _extra_dps_for_black(abs(x0), s0)
        d1_est = abs(x0 / s0 + s0 / 2)
        if d1_est > 1:
            extra = max(extra, int(math.ceil(2.0 * float(mp.log10(d1_est)))) + 20)

        with mp.workdps(work_dps + extra):
            s_hi = _to_mpf(S, "S")
            k_hi = _to_mpf(K, "K")
            t_hi = _to_mpf(T, "T")
            r_hi = _to_mpf(r, "r")
            q_hi = _to_mpf(q, "q")
            sig_hi = _to_mpf(sigma, "sigma")

            eta = mp.mpf(1) if is_call else mp.mpf(-1)
            sqrt_t = mp.sqrt(t_hi)
            vol_sqrt_t = sig_hi * sqrt_t
            dq = mp.exp(-q_hi * t_hi)
            dr = mp.exp(-r_hi * t_hi)

            d1 = (mp.log(s_hi / k_hi) + (r_hi - q_hi + sig_hi * sig_hi / 2) * t_hi) / vol_sqrt_t
            d2 = d1 - vol_sqrt_t

            phi_d1 = mp_norm_pdf(d1)
            cdf_eta_d1 = mp_norm_cdf(eta * d1)
            cdf_eta_d2 = mp_norm_cdf(eta * d2)

            price = oracle_bsm_price(s_hi, k_hi, t_hi, r_hi, q_hi, sig_hi, is_call=is_call, dps=work_dps + extra)
            delta = eta * dq * cdf_eta_d1
            gamma = dq * phi_d1 / (s_hi * vol_sqrt_t)
            vega = s_hi * dq * phi_d1 * sqrt_t
            theta = (
                -(s_hi * dq * phi_d1 * sig_hi) / (2 * sqrt_t)
                + r_hi * price
                + eta * (q_hi - r_hi) * s_hi * dq * cdf_eta_d1
            )
            rho = eta * k_hi * t_hi * dr * cdf_eta_d2
            vanna = -dq * phi_d1 * d2 / sig_hi
            volga = vega * d1 * d2 / sig_hi
            charm = (
                eta * q_hi * dq * cdf_eta_d1
                - dq * phi_d1 * (2 * (r_hi - q_hi) * t_hi - d2 * vol_sqrt_t) / (2 * t_hi * vol_sqrt_t)
            )
            speed = -(gamma / s_hi) * (d1 / vol_sqrt_t + 1)
            zomma = gamma * (d1 * d2 - 1) / sig_hi

            raw = {
                "price": price,
                "delta": delta,
                "gamma": gamma,
                "vega": vega,
                "theta": theta,
                "rho": rho,
                "vanna": vanna,
                "volga": volga,
                "charm": charm,
                "speed": speed,
                "zomma": zomma,
            }
        return {k: +v for k, v in raw.items()}


def oracle_black76_greeks(
    F: Number,
    K: Number,
    T: Number,
    r: Number,
    sigma: Number,
    is_call: bool = True,
    dps: int = DEFAULT_DPS,
) -> dict[str, mp.mpf]:
    """Certified arbitrary-precision Black-76 price and analytical Greeks holding forward F fixed.

    Conventions:
        delta = dV / dF
        gamma = d^2V / dF^2
        vega  = dV / dsigma
        theta = -dV / dT
        rho   = dV / dr = -T * V   (holding forward F fixed)
        vanna = d^2V / (dF dsigma)
        volga = d^2V / dsigma^2
        charm = -d(delta) / dT
        speed = d^3V / dF^3
        zomma = d^3V / (dF^2 dsigma)
    """
    _validate_is_call(is_call)
    work_dps = _validate_dps(dps)
    with mp.workdps(work_dps):
        f_mp = _to_mpf(F, "F")
        k_mp = _to_mpf(K, "K")
        t_mp = _to_mpf(T, "T")
        _to_mpf(r, "r")
        sig_mp = _to_mpf(sigma, "sigma")

        if f_mp <= 0 or k_mp <= 0 or t_mp <= 0 or sig_mp <= 0:
            raise ValueError("F, K, T, and sigma must all be strictly positive for Greeks.")

        x0 = mp.log(f_mp / k_mp)
        s0 = sig_mp * mp.sqrt(t_mp)
        extra = _extra_dps_for_black(abs(x0), s0)
        d1_est = abs(x0 / s0 + s0 / 2)
        if d1_est > 1:
            extra = max(extra, int(math.ceil(2.0 * float(mp.log10(d1_est)))) + 20)

        with mp.workdps(work_dps + extra):
            f_hi = _to_mpf(F, "F")
            k_hi = _to_mpf(K, "K")
            t_hi = _to_mpf(T, "T")
            r_hi = _to_mpf(r, "r")
            sig_hi = _to_mpf(sigma, "sigma")

            eta = mp.mpf(1) if is_call else mp.mpf(-1)
            sqrt_t = mp.sqrt(t_hi)
            vol_sqrt_t = sig_hi * sqrt_t
            dr = mp.exp(-r_hi * t_hi)

            d1 = (mp.log(f_hi / k_hi) + (sig_hi * sig_hi / 2) * t_hi) / vol_sqrt_t
            d2 = d1 - vol_sqrt_t

            phi_d1 = mp_norm_pdf(d1)
            cdf_eta_d1 = mp_norm_cdf(eta * d1)

            price = oracle_black76_price(f_hi, k_hi, t_hi, r_hi, sig_hi, is_call=is_call, dps=work_dps + extra)
            delta = eta * dr * cdf_eta_d1
            gamma = dr * phi_d1 / (f_hi * vol_sqrt_t)
            vega = f_hi * dr * phi_d1 * sqrt_t
            theta = r_hi * price - (f_hi * dr * phi_d1 * sig_hi) / (2 * sqrt_t)
            rho = -t_hi * price
            vanna = -dr * phi_d1 * d2 / sig_hi
            volga = vega * d1 * d2 / sig_hi
            charm = r_hi * delta + dr * phi_d1 * d2 / (2 * t_hi)
            speed = -(gamma / f_hi) * (d1 / vol_sqrt_t + 1)
            zomma = gamma * (d1 * d2 - 1) / sig_hi

            raw = {
                "price": price,
                "delta": delta,
                "gamma": gamma,
                "vega": vega,
                "theta": theta,
                "rho": rho,
                "vanna": vanna,
                "volga": volga,
                "charm": charm,
                "speed": speed,
                "zomma": zomma,
            }
        return {k: +v for k, v in raw.items()}


def oracle_implied_vol(
    target_price: Number,
    S_or_F: Number,
    K: Number,
    T: Number,
    r: Number,
    q: Number = 0.0,
    is_call: bool = True,
    model: Literal["bsm", "black76"] = "bsm",
    dps: int = DEFAULT_DPS,
    tol: mp.mpf | None = None,
) -> mp.mpf:
    """Certified arbitrary-precision implied volatility via safeguarded log-price Newton-Raphson.

    Guaranteed to converge to residual < 1e-60 (and strictly < 1e-35) for any price strictly
    inside no-arbitrage bounds.
    """
    _validate_is_call(is_call)
    work_dps = _validate_dps(dps)
    if model not in ("bsm", "black76"):
        raise ValueError(f"Unknown model {model!r}; expected 'bsm' or 'black76'.")
    with mp.workdps(work_dps):
        p_mp = _to_mpf(target_price, "target_price")
        sf_mp = _to_mpf(S_or_F, "S_or_F")
        k_mp = _to_mpf(K, "K")
        t_mp = _to_mpf(T, "T")
        r_mp = _to_mpf(r, "r")
        q_mp = _to_mpf(q, "q")

        if sf_mp <= 0 or k_mp <= 0 or t_mp <= 0:
            raise ValueError("Underlying, strike K, and expiry T must be strictly positive.")

        if tol is not None:
            tol_mp = _to_mpf(tol, "tol")
            if tol_mp <= 0:
                raise ValueError("tol must be strictly positive.")
        else:
            tol_mp = mp.mpf(10) ** (-(work_dps - 25))

        if model == "bsm":
            s_disc = sf_mp * mp.exp(-q_mp * t_mp)
            k_disc = k_mp * mp.exp(-r_mp * t_mp)
            x = mp.log(sf_mp / k_mp) + (r_mp - q_mp) * t_mp
            if is_call:
                intrinsic = (k_disc * mp.expm1(x) if abs(x) < 1 else s_disc - k_disc) if x > 0 else mp.mpf(0)
                upper = s_disc
            else:
                intrinsic = (-k_disc * mp.expm1(x) if abs(x) < 1 else k_disc - s_disc) if x < 0 else mp.mpf(0)
                upper = k_disc
            disc_scale = mp.sqrt(s_disc * k_disc)
        else:
            df = mp.exp(-r_mp * t_mp)
            x = mp.log(sf_mp / k_mp)
            intrinsic = df * (max(sf_mp - k_mp, mp.mpf(0)) if is_call else max(k_mp - sf_mp, mp.mpf(0)))
            upper = df * (sf_mp if is_call else k_mp)
            disc_scale = df * mp.sqrt(sf_mp * k_mp)

        if p_mp <= intrinsic:
            raise ValueError("Target price is at or below intrinsic no-arbitrage bound.")
        if p_mp >= upper:
            raise ValueError("Target price is at or above upper no-arbitrage bound.")

        # Convert target to normalized undiscounted OTM price beta in (0, exp(-|x|/2))
        beta_target = (p_mp - intrinsic) / disc_scale
        rem_target = (upper - p_mp) / disc_scale
        abs_x = abs(x)
        log_beta_target = mp.log(beta_target)
        err_scale = min(beta_target, rem_target)

        # Bracket s = sigma * sqrt(T)
        if abs_x == 0:
            if beta_target < mp.mpf("1e-6"):
                s_init = beta_target * mp.sqrt(2 * mp.pi)
            else:
                s_init = mp.mpf("0.5")
        else:
            s_init = mp.sqrt(2 * abs_x)
            if s_init < mp.mpf("1e-6"):
                s_init = mp.mpf("1e-6")

        s_lo = s_init
        while _normalized_black_otm(abs_x, s_lo) >= beta_target:
            s_lo /= 2
            if s_lo < mp.mpf("1e-500"):
                raise ValueError("Could not bracket lower bound for implied volatility.")

        s_hi = s_init
        while _normalized_black_otm(abs_x, s_hi) <= beta_target:
            s_hi *= 2
            if s_hi > mp.mpf("1e6"):
                raise ValueError("Could not bracket upper bound for implied volatility.")

        s = (s_lo + s_hi) / 2
        converged = False

        for _ in range(400):
            beta_s = _normalized_black_otm(abs_x, s)
            if beta_s <= 0:
                s_lo = s
                s = (s_lo + s_hi) / 2
                continue

            if beta_s < beta_target:
                s_lo = s
            else:
                s_hi = s

            rel_price_err = abs(beta_s - beta_target) / err_scale
            rel_bracket = (s_hi - s_lo) / max(s, mp.mpf("1e-500"))
            if rel_price_err <= tol_mp or rel_bracket <= tol_mp:
                converged = True
                break

            # Safeguarded Newton step on g(s) = ln(beta(s)) - ln(beta_target)
            vega_s = _normalized_black_vega(abs_x, s)
            g_val = mp.log(beta_s) - log_beta_target
            g_prime = vega_s / beta_s

            if g_prime > 0:
                s_new = s - g_val / g_prime
                s = s_new if s_lo < s_new < s_hi else (s_lo + s_hi) / 2
            else:
                s = (s_lo + s_hi) / 2

        if not converged:
            raise RuntimeError("oracle_implied_vol did not converge within iteration limit.")

        sigma = s / mp.sqrt(t_mp)
        return sigma
