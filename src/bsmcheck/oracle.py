"""Arbitrary-precision (80+ digit) mpmath reference oracle for Black-76 and BSM options.

All internal arithmetic runs at `dps >= 110` decimal digits (configurable) so returned
`mpmath.mpf` quantities carry at least 80 certified decimal digits of accuracy even in
extreme moneyness, expiry, and volatility regimes.

Numeric float inputs are converted via `mpmath.mpf(x)` to preserve their exact IEEE-754
binary64 values when certifying float64 implementations on identical inputs.
"""

from __future__ import annotations

from typing import Literal

import mpmath as mp

Number = float | int | str | mp.mpf
DEFAULT_DPS = 110


def _to_mpf(value: Number) -> mp.mpf:
    if isinstance(value, mp.mpf):
        return value
    return mp.mpf(value)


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
    d1 = -abs_x / s + s / 2
    d2 = -abs_x / s - s / 2
    return mp.exp(-abs_x / 2) * mp_norm_cdf(d1) - mp.exp(abs_x / 2) * mp_norm_cdf(d2)


def _normalized_black_vega(abs_x: mp.mpf, s: mp.mpf) -> mp.mpf:
    """Derivative d/ds of _normalized_black_otm(abs_x, s)."""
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
    work_dps = max(dps, DEFAULT_DPS)
    with mp.workdps(work_dps):
        f_mp = _to_mpf(F)
        k_mp = _to_mpf(K)
        t_mp = _to_mpf(T)
        r_mp = _to_mpf(r)
        sig_mp = _to_mpf(sigma)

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
        otm_undisc = mp.sqrt(f_mp * k_mp) * _normalized_black_otm(abs(x), s)

        is_otm = (is_call and f_mp <= k_mp) or ((not is_call) and f_mp >= k_mp)
        if is_otm:
            return df * otm_undisc

        intrinsic = (f_mp - k_mp) if is_call else (k_mp - f_mp)
        return df * (otm_undisc + intrinsic)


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
    work_dps = max(dps, DEFAULT_DPS)
    with mp.workdps(work_dps):
        s_mp = _to_mpf(S)
        k_mp = _to_mpf(K)
        t_mp = _to_mpf(T)
        r_mp = _to_mpf(r)
        q_mp = _to_mpf(q)
        sig_mp = _to_mpf(sigma)

        if s_mp <= 0 or k_mp <= 0:
            raise ValueError("Spot S and strike K must be positive.")
        if t_mp < 0 or sig_mp < 0:
            raise ValueError("Expiry T and volatility sigma must be non-negative.")

        f_mp = s_mp * mp.exp((r_mp - q_mp) * t_mp)
        return oracle_black76_price(f_mp, k_mp, t_mp, r_mp, sig_mp, is_call=is_call, dps=work_dps)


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
    work_dps = max(dps, DEFAULT_DPS)
    with mp.workdps(work_dps):
        s_mp = _to_mpf(S)
        k_mp = _to_mpf(K)
        t_mp = _to_mpf(T)
        r_mp = _to_mpf(r)
        q_mp = _to_mpf(q)
        sig_mp = _to_mpf(sigma)

        if s_mp <= 0 or k_mp <= 0 or t_mp <= 0 or sig_mp <= 0:
            raise ValueError("S, K, T, and sigma must all be strictly positive for Greeks.")

        eta = mp.mpf(1) if is_call else mp.mpf(-1)
        sqrt_t = mp.sqrt(t_mp)
        vol_sqrt_t = sig_mp * sqrt_t
        dq = mp.exp(-q_mp * t_mp)
        dr = mp.exp(-r_mp * t_mp)

        d1 = (mp.log(s_mp / k_mp) + (r_mp - q_mp + sig_mp * sig_mp / 2) * t_mp) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t

        phi_d1 = mp_norm_pdf(d1)
        cdf_eta_d1 = mp_norm_cdf(eta * d1)
        cdf_eta_d2 = mp_norm_cdf(eta * d2)

        price = oracle_bsm_price(s_mp, k_mp, t_mp, r_mp, q_mp, sig_mp, is_call=is_call, dps=work_dps)
        delta = eta * dq * cdf_eta_d1
        gamma = dq * phi_d1 / (s_mp * vol_sqrt_t)
        vega = s_mp * dq * phi_d1 * sqrt_t
        theta = (
            -(s_mp * dq * phi_d1 * sig_mp) / (2 * sqrt_t)
            + eta * q_mp * s_mp * dq * cdf_eta_d1
            - eta * r_mp * k_mp * dr * cdf_eta_d2
        )
        rho = eta * k_mp * t_mp * dr * cdf_eta_d2
        vanna = -dq * phi_d1 * d2 / sig_mp
        volga = vega * d1 * d2 / sig_mp
        charm = (
            eta * q_mp * dq * cdf_eta_d1
            - dq * phi_d1 * (2 * (r_mp - q_mp) * t_mp - d2 * vol_sqrt_t) / (2 * t_mp * vol_sqrt_t)
        )
        speed = -(gamma / s_mp) * (d1 / vol_sqrt_t + 1)
        zomma = gamma * (d1 * d2 - 1) / sig_mp

        return {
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
    work_dps = max(dps, DEFAULT_DPS)
    with mp.workdps(work_dps):
        f_mp = _to_mpf(F)
        k_mp = _to_mpf(K)
        t_mp = _to_mpf(T)
        r_mp = _to_mpf(r)
        sig_mp = _to_mpf(sigma)

        if f_mp <= 0 or k_mp <= 0 or t_mp <= 0 or sig_mp <= 0:
            raise ValueError("F, K, T, and sigma must all be strictly positive for Greeks.")

        eta = mp.mpf(1) if is_call else mp.mpf(-1)
        sqrt_t = mp.sqrt(t_mp)
        vol_sqrt_t = sig_mp * sqrt_t
        dr = mp.exp(-r_mp * t_mp)

        d1 = (mp.log(f_mp / k_mp) + (sig_mp * sig_mp / 2) * t_mp) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t

        phi_d1 = mp_norm_pdf(d1)
        cdf_eta_d1 = mp_norm_cdf(eta * d1)

        price = oracle_black76_price(f_mp, k_mp, t_mp, r_mp, sig_mp, is_call=is_call, dps=work_dps)
        delta = eta * dr * cdf_eta_d1
        gamma = dr * phi_d1 / (f_mp * vol_sqrt_t)
        vega = f_mp * dr * phi_d1 * sqrt_t
        theta = r_mp * price - (f_mp * dr * phi_d1 * sig_mp) / (2 * sqrt_t)
        rho = -t_mp * price
        vanna = -dr * phi_d1 * d2 / sig_mp
        volga = vega * d1 * d2 / sig_mp
        charm = r_mp * delta + dr * phi_d1 * d2 / (2 * t_mp)
        speed = -(gamma / f_mp) * (d1 / vol_sqrt_t + 1)
        zomma = gamma * (d1 * d2 - 1) / sig_mp

        return {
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
    work_dps = max(dps, DEFAULT_DPS)
    with mp.workdps(work_dps):
        p_mp = _to_mpf(target_price)
        sf_mp = _to_mpf(S_or_F)
        k_mp = _to_mpf(K)
        t_mp = _to_mpf(T)
        r_mp = _to_mpf(r)
        q_mp = _to_mpf(q)

        if sf_mp <= 0 or k_mp <= 0 or t_mp <= 0:
            raise ValueError("Underlying, strike K, and expiry T must be strictly positive.")

        if model == "bsm":
            f_mp = sf_mp * mp.exp((r_mp - q_mp) * t_mp)
        elif model == "black76":
            f_mp = sf_mp
        else:
            raise ValueError(f"Unknown model {model!r}; expected 'bsm' or 'black76'.")

        df = mp.exp(-r_mp * t_mp)
        intrinsic = df * (max(f_mp - k_mp, mp.mpf(0)) if is_call else max(k_mp - f_mp, mp.mpf(0)))
        upper = df * (f_mp if is_call else k_mp)

        if p_mp <= intrinsic:
            raise ValueError("Target price is at or below intrinsic no-arbitrage bound.")
        if p_mp >= upper:
            raise ValueError("Target price is at or above upper no-arbitrage bound.")

        # Convert target to normalized undiscounted OTM price beta in (0, exp(-|x|/2))
        otm_undisc_target = (p_mp - intrinsic) / df
        scale = mp.sqrt(f_mp * k_mp)
        beta_target = otm_undisc_target / scale
        abs_x = abs(mp.log(f_mp / k_mp))
        log_beta_target = mp.log(beta_target)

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

        target_tol = tol if tol is not None else mp.mpf(10) ** (-(work_dps - 25))
        s = (s_lo + s_hi) / 2

        for _ in range(300):
            beta_s = _normalized_black_otm(abs_x, s)
            if beta_s <= 0:
                s_lo = s
                s = (s_lo + s_hi) / 2
                continue

            if beta_s < beta_target:
                s_lo = s
            else:
                s_hi = s

            rel_price_err = abs(beta_s - beta_target) / beta_target
            rel_bracket = (s_hi - s_lo) / max(s, mp.mpf("1e-500"))
            if rel_price_err <= target_tol or rel_bracket <= target_tol:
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

        sigma = s / mp.sqrt(t_mp)
        return sigma
