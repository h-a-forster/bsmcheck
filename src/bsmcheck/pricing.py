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
from scipy.special import erf, erfc, erfcx
from scipy.stats import norm

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_SQRT_42 = math.sqrt(42.0)

# Precomputed 32-point Gauss-Legendre nodes/weights on [0, 1] for cancellation-free tail integral
_LEG_T, _LEG_W_RAW = np.polynomial.legendre.leggauss(32)
_LEG_UNIT_X = 0.5 * (_LEG_T + 1.0)
_LEG_UNIT_W = 0.5 * _LEG_W_RAW


def _validate_finite_real(val: float, name: str) -> float:
    if isinstance(val, bool) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    return float(val)


def _validate_is_call(is_call: object) -> bool:
    if not isinstance(is_call, bool):
        raise ValueError(f"is_call must be a bool, got {is_call!r}")
    return is_call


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

    u_max = 42.0 / (z1 + math.hypot(z1, _SQRT_42))
    u = u_max * _LEG_UNIT_X
    integrand = np.exp(-u * (u + 2.0 * z1)) * (-np.expm1(-(2.0 * delta) * u))
    return float(2.0 * _INV_SQRT_PI * u_max * np.dot(_LEG_UNIT_W, integrand))


def _stable_log_ratio(a: float, b: float) -> float:
    """Compute ln(a / b) with full 53-bit precision without overflow/underflow."""
    if a == b:
        return 0.0
    ratio = a / b
    if 0.75 < ratio < 1.25:
        return math.log1p((a - b) / b)
    if 1e-300 < ratio < 1e300:
        return math.log(ratio)
    return math.log(a) - math.log(b)


def _geom_mean(a: float, b: float) -> float:
    """Compute sqrt(a * b) with single rounding in normal range and without overflow/underflow."""
    prod = a * b
    if math.isfinite(prod) and prod > 1e-300:
        return math.sqrt(prod)
    return math.sqrt(a) * math.sqrt(b)


def _safe_discounted(base: float, rate: float, T: float) -> tuple[float, float]:
    """Return (base * exp(-rate * T), ln(base) - rate * T) without spurious OverflowError."""
    exponent = -rate * T
    log_val = math.log(base) + exponent
    if -700.0 < exponent < 700.0:
        val = base * math.exp(exponent)
        if math.isfinite(val):
            return val, log_val
    if log_val < -745.1332191019412:
        return 0.0, log_val
    if log_val > 709.782712893384:
        return math.inf, log_val
    return math.exp(log_val), log_val


def _stabilized_bsm_intrinsic(S_disc: float, K_disc: float, x: float, is_call: bool) -> float:
    """Cancellation-free discounted BSM intrinsic value from discounted legs and x = ln(F/K)."""
    if is_call:
        if x <= 0.0:
            return 0.0
        if not math.isfinite(S_disc):
            return math.inf
        if x < 0.25 and math.isfinite(K_disc) and K_disc > 0.0:
            return K_disc * math.expm1(x)
        return max(S_disc - K_disc, 0.0)
    if x >= 0.0:
        return 0.0
    if not math.isfinite(K_disc):
        return math.inf
    if x > -0.25 and math.isfinite(K_disc) and K_disc > 0.0:
        return -K_disc * math.expm1(x)
    return max(K_disc - S_disc, 0.0)


def normalized_black_otm_float64(abs_x: float, s: float) -> float:
    """Tail-stabilized float64 undiscounted OTM Black price normalized by sqrt(F * K).

    Arguments:
        abs_x: |ln(F / K)| >= 0
        s: total volatility sigma * sqrt(T) >= 0
    """
    abs_x = _validate_finite_real(abs_x, "abs_x")
    s = _validate_finite_real(s, "s")
    if abs_x < 0.0:
        raise ValueError(f"abs_x must be non-negative, got {abs_x}")
    if s < 0.0:
        raise ValueError(f"s must be non-negative, got {s}")
    if s == 0.0:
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
    abs_x = _validate_finite_real(abs_x, "abs_x")
    s = _validate_finite_real(s, "s")
    if abs_x < 0.0:
        raise ValueError(f"abs_x must be non-negative, got {abs_x}")
    if s < 0.0:
        raise ValueError(f"s must be non-negative, got {s}")
    if s == 0.0:
        return (-math.inf, math.inf)

    if abs_x == 0.0:
        if s > 2.0 * _SQRT_2:
            c = float(erfc(s / (2.0 * _SQRT_2)))
            log_beta = math.log1p(-c)
            beta = 1.0 - c
        else:
            beta = float(erf(s / (2.0 * _SQRT_2)))
            log_beta = math.log(beta)
        vega = math.exp(-0.125 * s * s) / _SQRT_2PI
        return (log_beta, vega / beta)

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

    # h < t: factor exp(-abs_x / 2) to avoid underflow for abs_x > 1490 and preserve log1p precision
    if t >= 0.5:
        neg_z1 = (t - h) / _SQRT_2
        z2 = (h + t) / _SQRT_2
        tail_sum = float(erfcx(neg_z1) + erfcx(z2))
        diff_ht = h - t
        exp_diff = math.exp(-0.5 * diff_ht * diff_ht)
        correction = 0.5 * exp_diff * tail_sum
        if correction < 1.0:
            log_beta = -0.5 * abs_x + math.log1p(-correction)
            ratio = exp_diff / (_SQRT_2PI * (1.0 - correction))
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
    F = _validate_finite_real(F, "F")
    K = _validate_finite_real(K, "K")
    T = _validate_finite_real(T, "T")
    r = _validate_finite_real(r, "r")
    sigma = _validate_finite_real(sigma, "sigma")
    _validate_is_call(is_call)
    if F <= 0.0 or K <= 0.0:
        raise ValueError("Forward F and strike K must be positive.")
    if T < 0.0 or sigma < 0.0:
        raise ValueError("Expiry T and volatility sigma must be non-negative.")

    df = math.exp(-r * T)
    s = sigma * math.sqrt(T)
    if T == 0.0 or sigma == 0.0 or s == 0.0:
        return df * (max(F - K, 0.0) if is_call else max(K - F, 0.0))

    ratio = F / K
    ln_fk = math.log(ratio) if (ratio > 0.0 and math.isfinite(ratio)) else (math.log(F) - math.log(K))
    d1 = (ln_fk + 0.5 * sigma * sigma * T) / s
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
    S = _validate_finite_real(S, "S")
    K = _validate_finite_real(K, "K")
    T = _validate_finite_real(T, "T")
    r = _validate_finite_real(r, "r")
    q = _validate_finite_real(q, "q")
    sigma = _validate_finite_real(sigma, "sigma")
    _validate_is_call(is_call)
    if S <= 0.0 or K <= 0.0:
        raise ValueError("Spot S and strike K must be positive.")
    if T < 0.0 or sigma < 0.0:
        raise ValueError("Expiry T and volatility sigma must be non-negative.")

    s = sigma * math.sqrt(T)
    if T == 0.0 or sigma == 0.0 or s == 0.0:
        dq = math.exp(-q * T)
        dr = math.exp(-r * T)
        return max(S * dq - K * dr, 0.0) if is_call else max(K * dr - S * dq, 0.0)

    ratio = S / K
    ln_sk = math.log(ratio) if (ratio > 0.0 and math.isfinite(ratio)) else (math.log(S) - math.log(K))
    d1 = (ln_sk + (r - q + 0.5 * sigma * sigma) * T) / s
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
    F = _validate_finite_real(F, "F")
    K = _validate_finite_real(K, "K")
    T = _validate_finite_real(T, "T")
    r = _validate_finite_real(r, "r")
    sigma = _validate_finite_real(sigma, "sigma")
    _validate_is_call(is_call)
    if F <= 0.0 or K <= 0.0:
        raise ValueError("Forward F and strike K must be positive.")
    if T < 0.0 or sigma < 0.0:
        raise ValueError("Expiry T and volatility sigma must be non-negative.")

    df, log_df = _safe_discounted(1.0, r, T)
    s = sigma * math.sqrt(T)
    if T == 0.0 or sigma == 0.0 or s == 0.0:
        intrinsic = max(F - K, 0.0) if is_call else max(K - F, 0.0)
        return 0.0 if intrinsic == 0.0 else df * intrinsic

    x = _stable_log_ratio(F, K)
    if math.isfinite(df) and df > 0.0:
        otm_undisc = _geom_mean(F, K) * normalized_black_otm_float64(abs(x), s)
        is_otm = (is_call and F <= K) or ((not is_call) and F >= K)
        if is_otm:
            return df * otm_undisc
        intrinsic = (F - K) if is_call else (K - F)
        return df * (otm_undisc + intrinsic)

    # Extreme discounting where df == 0.0 or df == inf: combine in log space without inf*0 NaN
    log_beta, _ = normalized_black_otm_log_and_ratio(abs(x), s)
    log_otm = log_df + 0.5 * (math.log(F) + math.log(K)) + log_beta
    if log_otm < -745.1332191019412:
        otm_disc = 0.0
    elif log_otm > 709.782712893384:
        otm_disc = math.inf
    else:
        otm_disc = math.exp(log_otm)

    is_otm = (is_call and F <= K) or ((not is_call) and F >= K)
    if is_otm:
        return otm_disc
    intrinsic = (F - K) if is_call else (K - F)
    log_intr = log_df + math.log(intrinsic)
    if log_intr < -745.1332191019412:
        intr_disc = 0.0
    elif log_intr > 709.782712893384:
        intr_disc = math.inf
    else:
        intr_disc = math.exp(log_intr)
    return otm_disc + intr_disc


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
    S = _validate_finite_real(S, "S")
    K = _validate_finite_real(K, "K")
    T = _validate_finite_real(T, "T")
    r = _validate_finite_real(r, "r")
    q = _validate_finite_real(q, "q")
    sigma = _validate_finite_real(sigma, "sigma")
    _validate_is_call(is_call)
    if S <= 0.0 or K <= 0.0:
        raise ValueError("Spot S and strike K must be positive.")
    if T < 0.0 or sigma < 0.0:
        raise ValueError("Expiry T and volatility sigma must be non-negative.")

    # Preserve precision in log(F / K) = log(S / K) + (r - q) * T and work directly in discounted coordinates
    x = _stable_log_ratio(S, K) + (r - q) * T
    S_disc, log_S_disc = _safe_discounted(S, q, T)
    K_disc, log_K_disc = _safe_discounted(K, r, T)

    s = sigma * math.sqrt(T)
    if T == 0.0 or sigma == 0.0 or s == 0.0:
        return _stabilized_bsm_intrinsic(S_disc, K_disc, x, is_call)

    # OTM value is strictly bounded above by min(S_disc, K_disc)
    if S_disc == 0.0 or K_disc == 0.0:
        otm_disc = 0.0
    elif math.isfinite(S_disc) and math.isfinite(K_disc):
        otm_disc = _geom_mean(S_disc, K_disc) * normalized_black_otm_float64(abs(x), s)
    else:
        log_beta, _ = normalized_black_otm_log_and_ratio(abs(x), s)
        log_otm = 0.5 * (log_S_disc + log_K_disc) + log_beta
        if log_otm < -745.1332191019412:
            otm_disc = 0.0
        elif log_otm > 709.782712893384:
            otm_disc = math.inf
        else:
            otm_disc = math.exp(log_otm)

    is_otm = (is_call and x <= 0.0) or ((not is_call) and x >= 0.0)
    if is_otm:
        return otm_disc

    intrinsic = _stabilized_bsm_intrinsic(S_disc, K_disc, x, is_call)
    return otm_disc + intrinsic
