"""Float64 Greeks via analytical formulas, central finite differences, and complex-step differentiation.

Supports Black-Scholes-Merton (BSM) and Black-76 models.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable

from scipy.special import erfc

from bsmcheck.pricing import (
    _stable_log_ratio,
    naive_bsm_price,
    stabilized_bsm_price,
)

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _norm_cdf_real(x: float) -> float:
    """Accurate float64 normal CDF via erfc across the full real line."""
    return 0.5 * float(erfc(-x / _SQRT_2))


def _norm_pdf_real(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _norm_cdf_complex(z: complex) -> complex:
    """Analytic continuation of normal CDF for complex-step differentiation."""
    return 0.5 * complex(erfc(-z / _SQRT_2))


def _stable_log_ratio_complex(a: complex, b: complex) -> complex:
    """Compute ln(a / b) in complex arithmetic without cancellation when a ~ b."""
    z = (a - b) / b
    if abs(z) < 0.25:
        x = z.real
        y = z.imag
        return complex(0.5 * math.log1p(2.0 * x + x * x + y * y), math.atan2(y, 1.0 + x))
    return cmath.log(a / b)


def complex_bsm_price(
    S: complex,
    K: complex,
    T: complex,
    r: complex,
    q: complex,
    sigma: complex,
    is_call: bool = True,
) -> complex:
    """Analytic complex-valued BSM price for complex-step differentiation."""
    sqrt_t = cmath.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (_stable_log_ratio_complex(S, K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    dq = cmath.exp(-q * T)
    dr = cmath.exp(-r * T)
    if is_call:
        return S * dq * _norm_cdf_complex(d1) - K * dr * _norm_cdf_complex(d2)
    return K * dr * _norm_cdf_complex(-d2) - S * dq * _norm_cdf_complex(-d1)


def complex_bsm_delta(
    S: complex,
    K: complex,
    T: complex,
    r: complex,
    q: complex,
    sigma: complex,
    is_call: bool = True,
) -> complex:
    """Analytic complex-valued BSM Delta for cancellation-free 2nd-order complex-step Greeks."""
    sqrt_t = cmath.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (_stable_log_ratio_complex(S, K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    dq = cmath.exp(-q * T)
    if is_call:
        return dq * _norm_cdf_complex(d1)
    return -dq * _norm_cdf_complex(-d1)


def complex_bsm_vega(
    S: complex,
    K: complex,
    T: complex,
    r: complex,
    q: complex,
    sigma: complex,
) -> complex:
    """Analytic complex-valued BSM Vega for cancellation-free Volga via complex step."""
    sqrt_t = cmath.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (_stable_log_ratio_complex(S, K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    dq = cmath.exp(-q * T)
    phi_d1 = cmath.exp(-0.5 * d1 * d1) / _SQRT_2PI
    return S * dq * phi_d1 * sqrt_t


def analytical_bsm_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
) -> dict[str, float]:
    """Float64 analytical BSM price and 1st/2nd/3rd-order Greeks using erfc-stabilized CDF."""
    if S <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        raise ValueError("S, K, T, and sigma must be strictly positive.")

    eta = 1.0 if is_call else -1.0
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    dq = math.exp(-q * T)
    dr = math.exp(-r * T)

    d1 = (_stable_log_ratio(S, K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    phi_d1 = _norm_pdf_real(d1)
    cdf_eta_d1 = _norm_cdf_real(eta * d1)
    cdf_eta_d2 = _norm_cdf_real(eta * d2)

    price = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=is_call)
    delta = eta * dq * cdf_eta_d1
    gamma = dq * phi_d1 / (S * vol_sqrt_t)
    vega = S * dq * phi_d1 * sqrt_t
    theta = (
        -(S * dq * phi_d1 * sigma) / (2.0 * sqrt_t)
        + eta * q * S * dq * cdf_eta_d1
        - eta * r * K * dr * cdf_eta_d2
    )
    rho = eta * K * T * dr * cdf_eta_d2
    vanna = -dq * phi_d1 * d2 / sigma
    volga = vega * d1 * d2 / sigma
    charm = (
        eta * q * dq * cdf_eta_d1
        - dq * phi_d1 * (2.0 * (r - q) * T - d2 * vol_sqrt_t) / (2.0 * T * vol_sqrt_t)
    )
    speed = -(gamma / S) * (d1 / vol_sqrt_t + 1.0)
    zomma = gamma * (d1 * d2 - 1.0) / sigma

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


def fd_bsm_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
    rel_h: float = 1e-4,
    pricer: Callable[..., float] = stabilized_bsm_price,
) -> dict[str, float]:
    """Central finite-difference (bump-and-reprice) BSM Greeks with relative bump `rel_h`."""
    h_s = rel_h * S
    h_sig = rel_h * sigma
    h_t = min(rel_h * T, 0.49 * T)
    h_r = rel_h * max(abs(r), 1.0)

    v0 = pricer(S, K, T, r, q, sigma, is_call)
    vs_p = pricer(S + h_s, K, T, r, q, sigma, is_call)
    vs_m = pricer(S - h_s, K, T, r, q, sigma, is_call)

    vsig_p = pricer(S, K, T, r, q, sigma + h_sig, is_call)
    vsig_m = pricer(S, K, T, r, q, sigma - h_sig, is_call)

    vt_p = pricer(S, K, T + h_t, r, q, sigma, is_call)
    vt_m = pricer(S, K, T - h_t, r, q, sigma, is_call)

    vr_p = pricer(S, K, T, r + h_r, q, sigma, is_call)
    vr_m = pricer(S, K, T, r - h_r, q, sigma, is_call)

    v_pp = pricer(S + h_s, K, T, r, q, sigma + h_sig, is_call)
    v_pm = pricer(S + h_s, K, T, r, q, sigma - h_sig, is_call)
    v_mp = pricer(S - h_s, K, T, r, q, sigma + h_sig, is_call)
    v_mm = pricer(S - h_s, K, T, r, q, sigma - h_sig, is_call)

    delta = (vs_p - vs_m) / (2.0 * h_s)
    gamma = (vs_p - 2.0 * v0 + vs_m) / (h_s * h_s)
    vega = (vsig_p - vsig_m) / (2.0 * h_sig)
    theta = -(vt_p - vt_m) / (2.0 * h_t)
    rho = (vr_p - vr_m) / (2.0 * h_r)
    vanna = (v_pp - v_pm - v_mp + v_mm) / (4.0 * h_s * h_sig)
    volga = (vsig_p - 2.0 * v0 + vsig_m) / (h_sig * h_sig)

    return {
        "price": v0,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
        "vanna": vanna,
        "volga": volga,
    }


def complex_step_bsm_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
    rel_h: float = 1e-10,
) -> dict[str, float]:
    """Complex-step BSM Greeks.

    First-order Greeks use `Im(V(x + i*h)) / h` (zero subtractive cancellation).
    Second-order Greeks (`gamma`, `vanna`, `volga`) apply complex-step to the analytic
    first derivatives (`Im(Delta(S + i*h)) / h`, `Im(Delta(sigma + i*h)) / h`,
    `Im(Vega(sigma + i*h)) / h`), also avoiding subtractive cancellation completely.
    Also reports `gamma_naive_cs = 2*(V(S) - Re(V(S + i*h))) / h^2` to expose the classic
    second-order complex-step cancellation pitfall.
    """
    h_s = rel_h * S
    h_sig = rel_h * sigma
    h_t = rel_h * T
    h_r = rel_h * max(abs(r), 1.0)

    v0 = complex_bsm_price(S, K, T, r, q, sigma, is_call).real
    v_s = complex_bsm_price(complex(S, h_s), K, T, r, q, sigma, is_call)
    v_sig = complex_bsm_price(S, K, T, r, q, complex(sigma, h_sig), is_call)
    v_t = complex_bsm_price(S, K, complex(T, h_t), r, q, sigma, is_call)
    v_r = complex_bsm_price(S, K, T, complex(r, h_r), q, sigma, is_call)

    delta = v_s.imag / h_s
    vega = v_sig.imag / h_sig
    theta = -v_t.imag / h_t
    rho = v_r.imag / h_r

    # Cancellation-free 2nd-order Greeks via complex-step on analytic 1st derivatives
    gamma = complex_bsm_delta(complex(S, h_s), K, T, r, q, sigma, is_call).imag / h_s
    vanna = complex_bsm_delta(S, K, T, r, q, complex(sigma, h_sig), is_call).imag / h_sig
    volga = complex_bsm_vega(S, K, T, r, q, complex(sigma, h_sig)).imag / h_sig

    # Pure price-only 2nd-order complex step (still suffers O(eps / h^2) cancellation!)
    gamma_price_cs = 2.0 * (v0 - v_s.real) / (h_s * h_s)

    return {
        "price": v0,
        "delta": delta,
        "gamma": gamma,
        "gamma_price_cs": gamma_price_cs,
        "vega": vega,
        "theta": theta,
        "rho": rho,
        "vanna": vanna,
        "volga": volga,
    }


def fd_bsm_greeks_naive(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
    rel_h: float = 1e-4,
) -> dict[str, float]:
    """Convenience wrapper running central FD on the textbook naive BSM pricer."""
    return fd_bsm_greeks(S, K, T, r, q, sigma, is_call=is_call, rel_h=rel_h, pricer=naive_bsm_price)
