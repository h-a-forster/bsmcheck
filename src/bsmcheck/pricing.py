"""Float64 Black-76 and BSM option pricers: textbook naive vs. tail-stabilized erfc/erfcx.

Provides:
- `naive_black76_price` / `naive_bsm_price`: direct textbook `scipy.stats.norm.cdf(d1)/(d2)` form.
- `stabilized_black76_price` / `stabilized_bsm_price`: OTM-anchored, `erfc`/`erfcx` and
  cancellation-free quadrature-stabilized pricer recovering ITM prices via exact put-call parity.
- `normalized_black_otm_log_and_ratio`: underflow-free log-price and vega/price ratio in float64.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erf, erfcx
from scipy.stats import norm

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)

# Precomputed 32-point Gauss-Legendre nodes/weights on [0, 1] for cancellation-free tail integral
_LEG_T, _LEG_W_RAW = np.polynomial.legendre.leggauss(32)
_LEG_UNIT_X = 0.5 * (_LEG_T + 1.0)
_LEG_UNIT_W = 0.5 * _LEG_W_RAW


def _erfcx_diff_positive(z1: float, delta: float) -> float:
    """Compute erfcx(z1) - erfcx(z1 + delta) > 0 for z1 >= 0, delta > 0 without cancellation.

    Uses the strictly positive integral identity:
        erfcx(z1) - erfcx(z1 + delta) = (2 / sqrt(pi)) * int_0^inf exp(-u^2 - 2*z1*u) * (-expm1(-2*delta*u)) du
    truncated at u_max = 42 / (z1 + sqrt(z1^2 + 42)), where exp(-u_max^2 - 2*z1*u_max) = exp(-42) < 6e-19,
    and evaluated with 32-point Gauss-Legendre quadrature (full float64 precision for all z1 >= 0, delta > 0).
    """
    if delta <= 0.0:
        return 0.0

    # When delta is large compared to (1 + z1), direct subtraction loses at most ~2 bits.
    if delta >= 0.5 * (1.0 + z1):
        val = float(erfcx(z1) - erfcx(z1 + delta))
        if val > 0.0:
            return val

    u_max = 42.0 / (z1 + math.sqrt(z1 * z1 + 42.0))
    u = u_max * _LEG_UNIT_X
    integrand = np.exp(-u * (u + 2.0 * z1)) * (-np.expm1(-(2.0 * delta) * u))
    return float(2.0 * _INV_SQRT_PI * u_max * np.dot(_LEG_UNIT_W, integrand))


def _stable_log_ratio(a: float, b: float) -> float:
    """Compute ln(a / b) with full 53-bit precision even when a is very close to b."""
    rel = (a - b) / b
    if abs(rel) < 0.25:
        return math.log1p(rel)
    return math.log(a / b)


def _geom_mean(a: float, b: float) -> float:
    """Compute sqrt(a * b) with single rounding in normal range and without overflow/underflow."""
    prod = a * b
    if math.isfinite(prod) and prod > 1e-300:
        return math.sqrt(prod)
    return math.sqrt(a) * math.sqrt(b)


def normalized_black_otm_float64(abs_x: float, s: float) -> float:
    """Tail-stabilized float64 undiscounted OTM Black price normalized by sqrt(F * K).

    Arguments:
        abs_x: |ln(F / K)| >= 0
        s: total volatility sigma * sqrt(T) >= 0
    """
    if s <= 0.0:
        return 0.0
    if abs_x == 0.0:
        return float(erf(s / (2.0 * _SQRT_2)))

    h = abs_x / s
    t = 0.5 * s
    expo = -0.5 * (h * h + t * t)

    if h >= t:
        # d1 = -h + t <= 0, d2 = -h - t < 0 => both z1 >= 0 and z2 > 0
        if expo < -745.0:
            return 0.0
        z1 = (h - t) / _SQRT_2
        delta = _SQRT_2 * t
        diff = _erfcx_diff_positive(z1, delta)
        return 0.5 * math.exp(expo) * diff

    # h < t => d1 = t - h > 0, d2 = -(h + t) < 0
    if t < 0.5:
        d1 = t - h
        neg_d2 = h + t
        half_a = 0.5 * abs_x
        return 0.5 * (
            math.exp(-half_a) * float(erf(d1 / _SQRT_2))
            + math.exp(half_a) * float(erf(neg_d2 / _SQRT_2))
        ) - math.sinh(half_a)

    neg_z1 = (t - h) / _SQRT_2
    z2 = (h + t) / _SQRT_2
    tail_sum = float(erfcx(neg_z1) + erfcx(z2))
    half_a = 0.5 * abs_x
    base = math.exp(-half_a)
    # Factor exp(-half_a) to avoid overflow and preserve accuracy when expo is very negative
    correction = 0.5 * math.exp(-0.5 * (h - t) * (h - t)) * tail_sum
    return base * max(1.0 - correction, 0.0) if correction >= 1.0 else base - 0.5 * math.exp(expo) * tail_sum


def normalized_black_otm_log_and_ratio(abs_x: float, s: float) -> tuple[float, float]:
    """Compute (ln(beta), beta' / beta) without exponential underflow for abs_x >= 0, s > 0.

    Returns:
        (log_beta, vega_over_beta) where beta = normalized_black_otm_float64(abs_x, s).
    """
    if s <= 0.0:
        return (-math.inf, math.inf)

    if abs_x == 0.0:
        beta = float(erf(s / (2.0 * _SQRT_2)))
        vega = math.exp(-0.125 * s * s) / _SQRT_2PI
        return (math.log(beta), vega / beta)

    h = abs_x / s
    t = 0.5 * s
    expo = -0.5 * (h * h + t * t)

    if h >= t:
        z1 = (h - t) / _SQRT_2
        delta = _SQRT_2 * t
        diff = _erfcx_diff_positive(z1, delta)
        if diff <= 0.0:
            return (-math.inf, math.inf)
        log_beta = expo + math.log(0.5 * diff)
        ratio = _SQRT_2_OVER_PI / diff
        return (log_beta, ratio)

    beta = normalized_black_otm_float64(abs_x, s)
    if beta <= 0.0:
        return (-math.inf, math.inf)
    vega = math.exp(expo) / _SQRT_2PI
    return (math.log(beta), vega / beta)


def naive_black76_price(
    F: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    is_call: bool = True,
) -> float:
    """Textbook float64 Black-76 pricer using scipy.stats.norm.cdf(d1)/(d2)."""
    if F <= 0.0 or K <= 0.0:
        raise ValueError("Forward F and strike K must be positive.")
    if T < 0.0 or sigma < 0.0:
        raise ValueError("Expiry T and volatility sigma must be non-negative.")

    df = math.exp(-r * T)
    if T == 0.0 or sigma == 0.0:
        return df * (max(F - K, 0.0) if is_call else max(K - F, 0.0))

    s = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / s
    d2 = d1 - s
    if is_call:
        return float(df * (F * norm.cdf(d1) - K * norm.cdf(d2)))
    return float(df * (K * norm.cdf(-d2) - F * norm.cdf(-d1)))


def naive_bsm_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
) -> float:
    """Textbook float64 BSM pricer using scipy.stats.norm.cdf(d1)/(d2)."""
    if S <= 0.0 or K <= 0.0:
        raise ValueError("Spot S and strike K must be positive.")
    if T < 0.0 or sigma < 0.0:
        raise ValueError("Expiry T and volatility sigma must be non-negative.")

    if T == 0.0 or sigma == 0.0:
        dq = math.exp(-q * T)
        dr = math.exp(-r * T)
        return max(S * dq - K * dr, 0.0) if is_call else max(K * dr - S * dq, 0.0)

    s = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / s
    d2 = d1 - s
    dq = math.exp(-q * T)
    dr = math.exp(-r * T)
    if is_call:
        return float(S * dq * norm.cdf(d1) - K * dr * norm.cdf(d2))
    return float(K * dr * norm.cdf(-d2) - S * dq * norm.cdf(-d1))


def stabilized_black76_price(
    F: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    is_call: bool = True,
) -> float:
    """Tail-stabilized OTM-anchored float64 Black-76 pricer using erfc/erfcx and put-call parity."""
    if F <= 0.0 or K <= 0.0:
        raise ValueError("Forward F and strike K must be positive.")
    if T < 0.0 or sigma < 0.0:
        raise ValueError("Expiry T and volatility sigma must be non-negative.")

    df = math.exp(-r * T)
    if T == 0.0 or sigma == 0.0:
        return df * (max(F - K, 0.0) if is_call else max(K - F, 0.0))

    x = _stable_log_ratio(F, K)
    s = sigma * math.sqrt(T)
    otm_undisc = _geom_mean(F, K) * normalized_black_otm_float64(abs(x), s)

    is_otm = (is_call and F <= K) or ((not is_call) and F >= K)
    if is_otm:
        return df * otm_undisc

    intrinsic = (F - K) if is_call else (K - F)
    return df * (otm_undisc + intrinsic)


def stabilized_bsm_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
) -> float:
    """Tail-stabilized OTM-anchored float64 BSM pricer with continuous dividend yield q."""
    if S <= 0.0 or K <= 0.0:
        raise ValueError("Spot S and strike K must be positive.")
    if T < 0.0 or sigma < 0.0:
        raise ValueError("Expiry T and volatility sigma must be non-negative.")

    if T == 0.0 or sigma == 0.0:
        dq = math.exp(-q * T)
        dr = math.exp(-r * T)
        return max(S * dq - K * dr, 0.0) if is_call else max(K * dr - S * dq, 0.0)

    # Preserve precision in log(F / K) = log(S / K) + (r - q) * T
    x = _stable_log_ratio(S, K) + (r - q) * T
    s = sigma * math.sqrt(T)
    df = math.exp(-r * T)
    F = S * math.exp((r - q) * T)
    otm_undisc = _geom_mean(F, K) * normalized_black_otm_float64(abs(x), s)

    is_otm = (is_call and x <= 0.0) or ((not is_call) and x >= 0.0)
    if is_otm:
        return df * otm_undisc

    intrinsic = df * K * (math.expm1(x) if is_call else -math.expm1(x))
    return df * otm_undisc + intrinsic
