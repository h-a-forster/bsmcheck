"""Float64 Greeks via analytical formulas, central finite differences, and complex-step differentiation.

Supports Black-Scholes-Merton (BSM) float64 Greeks (see `oracle.py` for arbitrary-precision
BSM and Black-76 analytical Greeks).
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable

import numpy as np
from scipy.special import erf, erfc, erfcx

from bsmcheck.pricing import (
    _INV_SQRT_PI,
    _LEG_UNIT_W,
    _LEG_UNIT_X,
    _SQRT_42,
    _safe_discounted,
    _stable_log_ratio,
    naive_bsm_price,
    stabilized_bsm_price,
)

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _validate_greeks_inputs(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool,
    rel_h: float | None = None,
    *,
    require_rel_h_lt_one: bool = False,
) -> tuple[float, float, float, float, float, float]:
    if not isinstance(is_call, bool):
        raise ValueError(f"is_call must be a bool, got {is_call!r}")
    for name, val in (("S", S), ("K", K), ("T", T), ("r", r), ("q", q), ("sigma", sigma)):
        if isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
    if S <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        raise ValueError("S, K, T, and sigma must be strictly positive.")
    if rel_h is not None:
        if isinstance(rel_h, bool) or not math.isfinite(rel_h) or rel_h <= 0.0:
            raise ValueError(f"rel_h must be finite and strictly positive, got {rel_h!r}")
        if require_rel_h_lt_one and rel_h >= 1.0:
            raise ValueError(f"rel_h must be strictly less than 1.0 for central FD, got {rel_h!r}")
    return float(S), float(K), float(T), float(r), float(q), float(sigma)


def _norm_cdf_real(x: float) -> float:
    """Accurate float64 normal CDF via erfc across the full real line."""
    return 0.5 * float(erfc(-x / _SQRT_2))


def _norm_pdf_real(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _norm_cdf_complex(z: complex) -> complex:
    """Analytic continuation of normal CDF for complex-step differentiation."""
    return 0.5 * complex(erfc(-z / _SQRT_2))


def _stable_log_ratio_complex(a: complex, b: complex) -> complex:
    """Compute ln(a / b) in complex arithmetic without cancellation when a ~ b or overflow/underflow."""
    z = (a - b) / b
    if abs(z) < 0.25:
        x = z.real
        y = z.imag
        return complex(0.5 * math.log1p(2.0 * x + x * x + y * y), math.atan2(y, 1.0 + x))
    ratio = a / b
    mag = abs(ratio)
    if 1e-300 < mag < 1e300:
        return cmath.log(ratio)
    return cmath.log(a) - cmath.log(b)


def _expm1_complex(z: complex) -> complex:
    """Cancellation-free complex exp(z) - 1 for small |z|."""
    if abs(z) < 0.25:
        x = z.real
        y = z.imag
        exp_x = math.exp(x)
        sin_half = math.sin(0.5 * y)
        real_part = math.expm1(x) * math.cos(y) - 2.0 * sin_half * sin_half
        imag_part = exp_x * math.sin(y)
        return complex(real_part, imag_part)
    return cmath.exp(z) - 1.0


def _neg_expm1_complex_vec(z_arr: np.ndarray) -> np.ndarray:
    """Cancellation-free complex -(exp(z) - 1) on a 1D complex NumPy array."""
    x = z_arr.real
    y = z_arr.imag
    exp_x = np.exp(x)
    sin_half = np.sin(0.5 * y)
    real_part = -(np.expm1(x) * np.cos(y) - 2.0 * sin_half * sin_half)
    imag_part = -(exp_x * np.sin(y))
    return real_part + 1j * imag_part


def _erfcx_diff_complex(z1: complex, delta: complex) -> complex:
    """Holomorphic continuation of erfcx(z1) - erfcx(z1 + delta) via erfcx or fixed-real-limit Gauss-Legendre."""
    z1_re = max(z1.real, 0.0)
    if delta.real >= 0.5 * (1.0 + z1_re):
        return complex(erfcx(z1) - erfcx(z1 + delta))
    u_max = 42.0 / (z1_re + math.hypot(z1_re, _SQRT_42))
    u = u_max * _LEG_UNIT_X
    integrand = np.exp(-u * (u + 2.0 * z1)) * _neg_expm1_complex_vec(-(2.0 * delta) * u)
    return complex(2.0 * _INV_SQRT_PI * u_max * np.dot(_LEG_UNIT_W, integrand))


def complex_bsm_price(
    S: complex,
    K: complex,
    T: complex,
    r: complex,
    q: complex,
    sigma: complex,
    is_call: bool = True,
) -> complex:
    """Cancellation-free analytic complex-valued BSM price for complex-step differentiation.

    Uses the OTM-anchored holomorphic Gauss-Legendre/erfc representation so both real and
    imaginary parts avoid subtractive cancellation even in tiny sigma*sqrt(T) regimes.
    """
    sqrt_t = cmath.sqrt(T)
    s = sigma * sqrt_t
    x = _stable_log_ratio_complex(S, K) + (r - q) * T
    dq = cmath.exp(-q * T)
    dr = cmath.exp(-r * T)
    S_disc = S * dq
    K_disc = K * dr

    # Branch selection uses real parts only (constant along infinitesimal imaginary perturbations).
    # For macroscopic imaginary perturbations (>= 0.5 std devs), fall back to scipy.special.erfc
    # to avoid cmath.exp OverflowError on large Re(-h^2/2) = +Im(h)^2/2.
    ax = -x if x.real < 0.0 else x
    h = ax / s
    t = 0.5 * s
    small_imag = abs(h.imag) < 0.5 and abs(t.imag) < 0.5

    if small_imag and h.real >= t.real:
        # OTM tail regime (d1.real <= 0, d2.real < 0): strictly cancellation-free holomorphic integral
        z1 = (h - t) / _SQRT_2
        delta_c = _SQRT_2 * t
        expo = -0.5 * (h * h + t * t)
        otm_disc = 0.5 * cmath.sqrt(S_disc * K_disc) * cmath.exp(expo) * _erfcx_diff_complex(z1, delta_c)
    elif small_imag and t.real < 0.5:
        # Near-ATM small-vol regime (d1.real > 0, -d2.real > 0): avoid S*Phi(d1) - K*Phi(d2) cancellation
        d1 = t - h
        neg_d2 = h + t
        erf_d1 = complex(erf(d1 / _SQRT_2))
        erf_nd2 = complex(erf(neg_d2 / _SQRT_2))
        if x.real <= 0.0:
            # OTM call: 0.5*(S_disc - K_disc) + 0.5*(S_disc*erf(d1/sqrt2) + K_disc*erf(-d2/sqrt2))
            otm_disc = 0.5 * K_disc * _expm1_complex(x) + 0.5 * (S_disc * erf_d1 + K_disc * erf_nd2)
        else:
            # OTM put: 0.5*(K_disc - S_disc) + 0.5*(K_disc*erf(d1/sqrt2) + S_disc*erf(-d2/sqrt2))
            otm_disc = -0.5 * K_disc * _expm1_complex(x) + 0.5 * (K_disc * erf_d1 + S_disc * erf_nd2)
    else:
        # Moderate/large vol near ATM or macroscopic imaginary perturbation: direct complex erfc
        d1_c = (x + 0.5 * s * s) / s
        d2_c = d1_c - s
        if x.real <= 0.0:
            otm_disc = S_disc * _norm_cdf_complex(d1_c) - K_disc * _norm_cdf_complex(d2_c)
        else:
            otm_disc = K_disc * _norm_cdf_complex(-d2_c) - S_disc * _norm_cdf_complex(-d1_c)

    is_otm = (is_call and x.real <= 0.0) or ((not is_call) and x.real > 0.0)
    if is_otm:
        return otm_disc

    if abs(x.real) < 0.25:
        intrinsic = K_disc * _expm1_complex(x) if is_call else -K_disc * _expm1_complex(x)
    else:
        intrinsic = (S_disc - K_disc) if is_call else (K_disc - S_disc)
    return otm_disc + intrinsic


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
    S, K, T, r, q, sigma = _validate_greeks_inputs(S, K, T, r, q, sigma, is_call)

    eta = 1.0 if is_call else -1.0
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    dq, _ = _safe_discounted(1.0, q, T)
    dr, _ = _safe_discounted(1.0, r, T)

    d1 = (_stable_log_ratio(S, K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    cdf_eta_d1 = _norm_cdf_real(eta * d1)
    cdf_eta_d2 = _norm_cdf_real(eta * d2)

    if d1 * d1 > 1400.0 or abs(q * T) > 700.0:
        log_dq_phi = -q * T - 0.5 * d1 * d1 - _HALF_LOG_2PI
        log_s_dq_phi = math.log(S) + log_dq_phi
        log_gamma = log_dq_phi - math.log(S) - math.log(vol_sqrt_t)

        def _exp_clamped(lv: float) -> float:
            if lv < -745.1332191019412:
                return 0.0
            if lv > 709.782712893384:
                return math.inf
            return math.exp(lv)

        dq_phi = _exp_clamped(log_dq_phi)
        s_dq_phi = _exp_clamped(log_s_dq_phi)
        gamma = _exp_clamped(log_gamma)
    else:
        phi_d1 = _norm_pdf_real(d1)
        dq_phi = dq * phi_d1
        s_dq_phi = (S * dq) * phi_d1
        gamma = dq_phi / (S * vol_sqrt_t)

    price = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=is_call)
    delta = eta * dq * cdf_eta_d1
    vega = s_dq_phi * sqrt_t
    # Cancellation-free identity: eta*q*S*dq*Phi(eta*d1) - eta*r*K*dr*Phi(eta*d2) = r*price + eta*(q-r)*S*dq*Phi(eta*d1)
    theta = -(s_dq_phi * sigma) / (2.0 * sqrt_t) + r * price + eta * (q - r) * S * dq * cdf_eta_d1
    rho = eta * K * T * dr * cdf_eta_d2
    vanna = -dq_phi * d2 / sigma
    volga = vega * d1 * d2 / sigma
    charm = (
        eta * q * dq * cdf_eta_d1
        - dq_phi * (2.0 * (r - q) * T - d2 * vol_sqrt_t) / (2.0 * T * vol_sqrt_t)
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
    S, K, T, r, q, sigma = _validate_greeks_inputs(
        S, K, T, r, q, sigma, is_call, rel_h=rel_h, require_rel_h_lt_one=True
    )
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
    Also reports `gamma_price_cs = 2*(V(S) - Re(V(S + i*h))) / h^2` to expose the classic
    second-order complex-step cancellation pitfall.
    """
    S, K, T, r, q, sigma = _validate_greeks_inputs(S, K, T, r, q, sigma, is_call, rel_h=rel_h)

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
