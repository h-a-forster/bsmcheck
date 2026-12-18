"""American option pricing models and high-accuracy tree benchmarks.

Implements:
- `baw_american_price`: Barone-Adesi & Whaley (1987) quadratic approximation.
- `bs2002_american_price`: Bjerksund & Stensland (2002) two-step flat-boundary approximation.
- `crr_american_price`: Cox-Ross-Rubinstein (1979) binomial tree.
- `leisen_reimer_american_price`: Leisen & Reimer (1996) Peizer-Pratt Method 2 binomial tree.
- `richardson_lr_american_price`: Richardson-extrapolated Leisen-Reimer exact benchmark.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erfc, erfcx

from bsmcheck.pricing import stabilized_bsm_price

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
# 24-point Gauss-Legendre nodes/weights on [0, 1] for fast 15-digit bivariate normal CDF
_GL_T, _GL_W = np.polynomial.legendre.leggauss(24)
_GL_U = 0.5 * (_GL_T + 1.0)
_GL_WU = 0.5 * _GL_W


def _ncdf(x: float) -> float:
    return 0.5 * float(erfc(-x / _SQRT_2))


def _npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def bvn_cdf(a: float, b: float, rho: float) -> float:
    """Fast, accurate (~1e-15) standard bivariate normal CDF P(X <= a, Y <= b; corr=rho).

    Uses Plackett's exact differential identity:
        d/dr M(a, b; r) = phi_2(a, b; r)
    integrated from 0 to rho via 24-point Gauss-Legendre quadrature (splitting near |rho| -> 1
    via Drezner-Wesolowsky transform).
    """
    if math.isinf(a) or math.isinf(b):
        if a == -math.inf or b == -math.inf:
            return 0.0
        if a == math.inf:
            return _ncdf(b)
        return _ncdf(a)

    if abs(rho) < 1e-15:
        return _ncdf(a) * _ncdf(b)
    if rho >= 1.0 - 1e-15:
        return _ncdf(min(a, b))
    if rho <= -1.0 + 1e-15:
        return max(_ncdf(a) + _ncdf(b) - 1.0, 0.0)

    # For |rho| <= 0.925, direct Gauss-Legendre on Plackett's integral from 0 to rho is 15-digit exact.
    if abs(rho) <= 0.925:
        r = rho * _GL_U
        one_m_r2 = 1.0 - r * r
        expo = -(a * a - 2.0 * r * a * b + b * b) / (2.0 * one_m_r2)
        integrand = np.exp(expo) / np.sqrt(one_m_r2)
        return float(_ncdf(a) * _ncdf(b) + (rho / (2.0 * math.pi)) * np.dot(_GL_WU, integrand))

    # Near |rho| -> 1, integrate from sin(theta) using asin substitution to remove the 1/sqrt(1-r^2) singularity
    # M(a, b; rho) = M(a, b; sign) - int_{arcsin(|rho|)}^{pi/2} ... (Genz 2004 transformation)
    sgn = 1.0 if rho > 0.0 else -1.0
    b_eff = sgn * b
    # Compute M(a, b_eff; |rho|) using theta = arcsin(r) in [0, arcsin(|rho|)]
    # Better yet: integrate from theta0 = arcsin(|rho|) to pi/2 from the exact boundary r = 1!
    theta0 = math.asin(abs(rho))
    theta_span = 0.5 * math.pi - theta0
    theta = theta0 + theta_span * _GL_U
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    # Using d/dtheta M(a, b_eff; sin(theta)) = (1/(2*pi)) * exp(-(a^2 + b_eff^2 - 2*a*b_eff*sin(theta)) / (2*cos^2(theta)))
    # Rewrite exponent stably as -((a - b_eff)^2 / (2*cos^2) + a*b_eff*(1 - sin)/(cos^2))
    denom = 2.0 * cos_t * cos_t
    num = (a - b_eff) ** 2 + 2.0 * a * b_eff * (1.0 - sin_t)
    expo = -num / denom
    delta = float((theta_span / (2.0 * math.pi)) * np.dot(_GL_WU, np.exp(expo)))
    val_pos = _ncdf(min(a, b_eff)) - delta
    if sgn > 0.0:
        return val_pos
    return _ncdf(a) - val_pos


def _baw_call(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """Barone-Adesi & Whaley (1987) American call approximation."""
    eu = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=True)
    b = r - q
    if b >= r and r >= 0.0:
        return eu

    sig2 = sigma * sigma
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    n_param = 2.0 * b / sig2
    m_param = 2.0 * r / sig2
    m_over_k = 2.0 / (sig2 * T) if abs(r * T) < 1e-10 else m_param / (-math.expm1(-r * T))

    disc = (n_param - 1.0) ** 2 + 4.0 * m_over_k
    if disc < 0.0:
        return max(eu, S - K)
    q2 = 0.5 * (-(n_param - 1.0) + math.sqrt(disc))
    if q2 <= 1.0:
        return max(eu, S - K)

    # Seed S* using BAW's perpetual boundary approximation
    disc_inf = (n_param - 1.0) ** 2 + 4.0 * max(m_param, 0.0)
    q2_inf = 0.5 * (-(n_param - 1.0) + math.sqrt(disc_inf))
    if q2_inf <= 1.0:
        s_star = K * 1.5
    else:
        s_inf = K / (1.0 - 1.0 / q2_inf)
        h2 = -(b * T + 2.0 * vol_sqrt_t) * K / max(s_inf - K, 1e-12)
        s_star = K + (s_inf - K) * (1.0 - math.exp(min(h2, 50.0)))
    s_star = max(s_star, K * (1.0 + 1e-9))

    dq = math.exp(-q * T)
    for _ in range(100):
        d1 = (math.log(s_star / K) + (b + 0.5 * sig2) * T) / vol_sqrt_t
        c_star = stabilized_bsm_price(s_star, K, T, r, q, sigma, is_call=True)
        nd1 = _ncdf(d1)
        lhs = s_star - K
        rhs = c_star + (1.0 - dq * nd1) * s_star / q2
        bi = dq * nd1 * (1.0 - 1.0 / q2) + (1.0 - dq * _npdf(d1) / vol_sqrt_t) / q2
        err = lhs - rhs
        if abs(err) <= 1e-11 * K:
            break
        denom = 1.0 - bi
        if abs(denom) < 1e-14:
            break
        s_next = s_star - err / denom
        if s_next <= K:
            s_next = 0.5 * (s_star + K)
        if abs(s_next - s_star) <= 1e-12 * s_star:
            s_star = s_next
            break
        s_star = s_next

    if S >= s_star:
        return S - K
    d1_star = (math.log(s_star / K) + (b + 0.5 * sig2) * T) / vol_sqrt_t
    a2 = (s_star / q2) * (1.0 - dq * _ncdf(d1_star))
    val = eu + a2 * ((S / s_star) ** q2)
    return max(val, eu, S - K)


def _baw_put(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """Barone-Adesi & Whaley (1987) American put approximation (direct formulation)."""
    eu = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=False)
    if r <= 0.0 and q >= 0.0:
        return max(eu, K - S)

    b = r - q
    sig2 = sigma * sigma
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    n_param = 2.0 * b / sig2
    m_param = 2.0 * r / sig2
    m_over_k = 2.0 / (sig2 * T) if abs(r * T) < 1e-10 else m_param / (-math.expm1(-r * T))

    disc = (n_param - 1.0) ** 2 + 4.0 * m_over_k
    if disc < 0.0:
        return max(eu, K - S)
    q1 = 0.5 * (-(n_param - 1.0) - math.sqrt(disc))
    if q1 >= 0.0:
        return max(eu, K - S)

    disc_inf = (n_param - 1.0) ** 2 + 4.0 * max(m_param, 0.0)
    q1_inf = 0.5 * (-(n_param - 1.0) - math.sqrt(disc_inf))
    s_inf = K / (1.0 - 1.0 / q1_inf) if q1_inf < 0.0 else 0.5 * K
    h1 = (b * T - 2.0 * vol_sqrt_t) * K / max(K - s_inf, 1e-12)
    s_star = s_inf + (K - s_inf) * math.exp(min(h1, 50.0))
    s_star = min(max(s_star, 1e-9 * K), K * (1.0 - 1e-9))

    dq = math.exp(-q * T)
    for _ in range(100):
        d1 = (math.log(s_star / K) + (b + 0.5 * sig2) * T) / vol_sqrt_t
        p_star = stabilized_bsm_price(s_star, K, T, r, q, sigma, is_call=False)
        n_neg_d1 = _ncdf(-d1)
        lhs = K - s_star
        rhs = p_star - (1.0 - dq * n_neg_d1) * s_star / q1
        bi = -dq * n_neg_d1 * (1.0 - 1.0 / q1) - (1.0 + dq * _npdf(d1) / vol_sqrt_t) / q1
        err = lhs - rhs
        if abs(err) <= 1e-11 * K:
            break
        denom = -1.0 - bi
        if abs(denom) < 1e-14:
            break
        s_next = s_star - err / denom
        if s_next <= 0.0:
            s_next = 0.5 * s_star
        elif s_next >= K:
            s_next = 0.5 * (s_star + K)
        if abs(s_next - s_star) <= 1e-12 * max(s_star, 1e-12):
            s_star = s_next
            break
        s_star = s_next

    if S <= s_star:
        return K - S
    d1_star = (math.log(s_star / K) + (b + 0.5 * sig2) * T) / vol_sqrt_t
    a1 = -(s_star / q1) * (1.0 - dq * _ncdf(-d1_star))
    val = eu + a1 * ((S / s_star) ** q1)
    return max(val, eu, K - S)


def baw_american_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
) -> float:
    """Barone-Adesi & Whaley (1987) American option approximation."""
    if S <= 0.0 or K <= 0.0:
        raise ValueError("S and K must be positive.")
    if T <= 0.0 or sigma <= 0.0:
        return max(S - K, 0.0) if is_call else max(K - S, 0.0)
    if is_call:
        return _baw_call(S, K, T, r, q, sigma)
    return _baw_put(S, K, T, r, q, sigma)


def _scaled_ncdf(log_scale: float, x: float) -> float:
    """Compute exp(log_scale) * Phi(x) without intermediate overflow or inf*0 NaN."""
    if x >= 0.0:
        if log_scale > 700.0:
            return math.inf
        return math.exp(log_scale) * _ncdf(x)
    # x < 0: exp(log_scale) * 0.5 * exp(-x^2/2) * erfcx(-x/sqrt(2))
    expo = log_scale - 0.5 * x * x
    if expo < -745.0:
        return 0.0
    if expo > 700.0:
        return math.inf
    return 0.5 * math.exp(expo) * float(erfcx(-x / _SQRT_2))


def _scaled_bvn(log_scale: float, a: float, b: float, rho: float) -> float:
    """Compute exp(log_scale) * bvn_cdf(a, b, rho) safely without inf*0 NaN."""
    prob = bvn_cdf(a, b, rho)
    if prob <= 0.0:
        return 0.0
    val = log_scale + math.log(prob)
    if val < -745.0:
        return 0.0
    if val > 700.0:
        return math.inf
    return math.exp(val)


def _bs2002_phi_scaled(
    S: float,
    T: float,
    gamma: float,
    H: float,
    I_bound: float,
    r: float,
    b: float,
    sigma: float,
    log_prefactor: float = 0.0,
) -> float:
    """Evaluate exp(log_prefactor) * phi(S, T, gamma, H, I_bound) stably without S**beta overflow."""
    sig2 = sigma * sigma
    vol_sqrt_t = sigma * math.sqrt(T)
    lam = -r + gamma * b + 0.5 * gamma * (gamma - 1.0) * sig2
    kappa = (2.0 * b) / sig2 + (2.0 * gamma - 1.0)
    d = -(math.log(S / H) + (b + (gamma - 0.5) * sig2) * T) / vol_sqrt_t
    log_i_over_s = math.log(I_bound / S)
    base_log = log_prefactor + lam * T + gamma * math.log(S)
    term1 = _scaled_ncdf(base_log, d)
    term2 = _scaled_ncdf(base_log + kappa * log_i_over_s, d - 2.0 * log_i_over_s / vol_sqrt_t)
    return term1 - term2


def _bs2002_phi(
    S: float, T: float, gamma: float, H: float, I_bound: float, r: float, b: float, sigma: float
) -> float:
    return _bs2002_phi_scaled(S, T, gamma, H, I_bound, r, b, sigma, 0.0)


def _bs2002_psi_scaled(
    S: float,
    T: float,
    gamma: float,
    H: float,
    I2: float,
    I1: float,
    t1: float,
    r: float,
    b: float,
    sigma: float,
    log_prefactor: float = 0.0,
) -> float:
    """Evaluate exp(log_prefactor) * psi(...) stably without S**beta overflow."""
    sig2 = sigma * sigma
    vol_t1 = sigma * math.sqrt(t1)
    vol_T = sigma * math.sqrt(T)
    drift = b + (gamma - 0.5) * sig2

    e1 = -(math.log(S / I1) + drift * t1) / vol_t1
    e2 = -(math.log((I2 * I2) / (S * I1)) + drift * t1) / vol_t1
    e3 = -(math.log(S / I1) - drift * t1) / vol_t1
    e4 = -(math.log((I2 * I2) / (S * I1)) - drift * t1) / vol_t1

    f1 = -(math.log(S / H) + drift * T) / vol_T
    f2 = -(math.log((I2 * I2) / (S * H)) + drift * T) / vol_T
    f3 = -(math.log((I1 * I1) / (S * H)) + drift * T) / vol_T
    f4 = -(math.log((S * I1 * I1) / (H * I2 * I2)) + drift * T) / vol_T

    rho = math.sqrt(t1 / T)
    lam = -r + gamma * b + 0.5 * gamma * (gamma - 1.0) * sig2
    kappa = (2.0 * b) / sig2 + (2.0 * gamma - 1.0)

    log_i2_s = math.log(I2 / S)
    log_i1_s = math.log(I1 / S)
    log_i1_i2 = math.log(I1 / I2)
    base_log = log_prefactor + lam * T + gamma * math.log(S)

    m1 = _scaled_bvn(base_log, e1, f1, rho)
    m2 = _scaled_bvn(base_log + kappa * log_i2_s, e2, f2, rho)
    m3 = _scaled_bvn(base_log + kappa * log_i1_s, e3, f3, -rho)
    m4 = _scaled_bvn(base_log + kappa * log_i1_i2, e4, f4, -rho)

    return m1 - m2 - m3 + m4


def _bs2002_psi(
    S: float,
    T: float,
    gamma: float,
    H: float,
    I2: float,
    I1: float,
    t1: float,
    r: float,
    b: float,
    sigma: float,
) -> float:
    return _bs2002_psi_scaled(S, T, gamma, H, I2, I1, t1, r, b, sigma, 0.0)


def _bs2002_call(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """Bjerksund & Stensland (2002) two-step flat-boundary American call approximation."""
    eu = stabilized_bsm_price(S, K, T, r, q, sigma, is_call=True)
    b = r - q
    if b >= r:
        return eu

    sig2 = sigma * sigma
    beta = (0.5 - b / sig2) + math.sqrt((b / sig2 - 0.5) ** 2 + 2.0 * r / sig2)
    if beta <= 1.0:
        return max(eu, S - K)

    b_inf = (beta / (beta - 1.0)) * K
    b_zero = max(K, (r / (r - b)) * K) if (r - b) > 0.0 else K
    if b_inf <= b_zero:
        return max(eu, S - K)

    t1 = 0.5 * (math.sqrt(5.0) - 1.0) * T

    def _boundary(tau: float) -> float:
        h = -(b * tau + 2.0 * sigma * math.sqrt(tau)) * (K * K) / ((b_inf - b_zero) * b_zero)
        return b_zero + (b_inf - b_zero) * (1.0 - math.exp(min(h, 50.0)))

    I1 = _boundary(T - t1)
    I2 = _boundary(T)

    if S >= I2:
        return S - K

    log_a1 = math.log(I1 - K) - beta * math.log(I1)
    log_a2 = math.log(I2 - K) - beta * math.log(I2)
    lead = (I2 - K) * math.exp(beta * math.log(S / I2))

    val = (
        lead
        - _bs2002_phi_scaled(S, t1, beta, I2, I2, r, b, sigma, log_a2)
        + _bs2002_phi_scaled(S, t1, 1.0, I2, I2, r, b, sigma, 0.0)
        - _bs2002_phi_scaled(S, t1, 1.0, I1, I2, r, b, sigma, 0.0)
        - K * _bs2002_phi_scaled(S, t1, 0.0, I2, I2, r, b, sigma, 0.0)
        + K * _bs2002_phi_scaled(S, t1, 0.0, I1, I2, r, b, sigma, 0.0)
        + _bs2002_phi_scaled(S, t1, beta, I1, I2, r, b, sigma, log_a1)
        - _bs2002_psi_scaled(S, T, beta, I1, I2, I1, t1, r, b, sigma, log_a1)
        + _bs2002_psi_scaled(S, T, 1.0, I1, I2, I1, t1, r, b, sigma, 0.0)
        - _bs2002_psi_scaled(S, T, 1.0, K, I2, I1, t1, r, b, sigma, 0.0)
        - K * _bs2002_psi_scaled(S, T, 0.0, I1, I2, I1, t1, r, b, sigma, 0.0)
        + K * _bs2002_psi_scaled(S, T, 0.0, K, I2, I1, t1, r, b, sigma, 0.0)
    )
    if not math.isfinite(val):
        return max(eu, S - K)
    return max(val, eu, S - K)


def bs2002_american_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
) -> float:
    """Bjerksund & Stensland (2002) American option approximation.

    Uses the exact McDonald-Schroder put-call transformation for American puts:
        P_am(S, K, T, r, q, sigma) = C_am(K, S, T, q, r, sigma).
    """
    if S <= 0.0 or K <= 0.0:
        raise ValueError("S and K must be positive.")
    if T <= 0.0 or sigma <= 0.0:
        return max(S - K, 0.0) if is_call else max(K - S, 0.0)
    if is_call:
        return _bs2002_call(S, K, T, r, q, sigma)
    return _bs2002_call(K, S, T, q, r, sigma)


def _binomial_backward_induction(
    S: float,
    K: float,
    T: float,
    r: float,
    u: float,
    d: float,
    p: float,
    steps: int,
    is_call: bool,
) -> float:
    """Vectorized NumPy backward induction for an American binomial tree."""
    dt = T / steps
    disc = math.exp(-r * dt)
    disc_p = disc * p
    disc_q = disc * (1.0 - p)

    # Terminal asset prices S * u^j * d^(N-j) for j = 0..N
    j = np.arange(steps + 1, dtype=np.float64)
    log_u = math.log(u)
    log_d = math.log(d)
    spots = S * np.exp(j * log_u + (steps - j) * log_d)
    values = np.maximum(spots - K, 0.0) if is_call else np.maximum(K - spots, 0.0)

    # Step backward from i = steps - 1 down to 0
    inv_u = 1.0 / u
    for i in range(steps - 1, -1, -1):
        # Continuation value
        values = disc_p * values[1 : i + 2] + disc_q * values[0 : i + 1]
        # Spot prices at layer i: spots[k] for k=0..i equals previous spots[1..i+1] / u
        spots = spots[1 : i + 2] * inv_u
        intrinsic = np.maximum(spots - K, 0.0) if is_call else np.maximum(K - spots, 0.0)
        np.maximum(values, intrinsic, out=values)

    return float(values[0])


def crr_american_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
    steps: int = 100,
) -> float:
    """Cox-Ross-Rubinstein (1979) American option binomial tree pricer."""
    if S <= 0.0 or K <= 0.0:
        raise ValueError("S and K must be positive.")
    if steps < 1:
        raise ValueError("steps must be >= 1.")
    if T <= 0.0 or sigma <= 0.0:
        return max(S - K, 0.0) if is_call else max(K - S, 0.0)

    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"CRR risk-neutral probability out of [0, 1]: p={p:.6g} (increase steps).")
    return _binomial_backward_induction(S, K, T, r, u, d, p, steps, is_call)


def _peizer_pratt_inv2(z: float, n: int) -> float:
    """Peizer-Pratt Method 2 inversion used by Leisen & Reimer (1996)."""
    denom = n + (1.0 / 3.0) + 0.1 / (n + 1.0)
    term = (z / denom) ** 2 * (n + 1.0 / 6.0)
    val = 0.5 + math.copysign(0.5 * math.sqrt(-math.expm1(-term)), z)
    return val


def leisen_reimer_american_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
    steps: int = 101,
) -> float:
    """Leisen & Reimer (1996) Peizer-Pratt Method 2 American option binomial tree."""
    if S <= 0.0 or K <= 0.0:
        raise ValueError("S and K must be positive.")
    if steps < 3:
        raise ValueError("steps must be >= 3.")
    if steps % 2 == 0:
        steps += 1
    if T <= 0.0 or sigma <= 0.0:
        return max(S - K, 0.0) if is_call else max(K - S, 0.0)

    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    p_prime = _peizer_pratt_inv2(d1, steps)
    p = _peizer_pratt_inv2(d2, steps)
    dt = T / steps
    growth = math.exp((r - q) * dt)
    u = growth * (p_prime / p)
    d = (growth - p * u) / (1.0 - p)
    if u <= 0.0 or d <= 0.0 or not (0.0 < p < 1.0):
        # Fallback to CRR if extreme parameters push LR outside valid tree bounds
        return crr_american_price(S, K, T, r, q, sigma, is_call=is_call, steps=steps)
    return _binomial_backward_induction(S, K, T, r, u, d, p, steps, is_call)


def richardson_lr_american_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
    n_coarse: int = 2001,
    n_fine: int = 4001,
) -> float:
    """Richardson-extrapolated Leisen-Reimer high-accuracy American option benchmark.

    Uses first-order Richardson extrapolation `(n_fine * V(n_fine) - n_coarse * V(n_coarse)) / (n_fine - n_coarse)`
    which cancels the smooth O(1/N) free-boundary discretization bias of American LR trees.
    """
    if n_coarse % 2 == 0:
        n_coarse += 1
    if n_fine % 2 == 0:
        n_fine += 1
    if n_fine <= n_coarse:
        raise ValueError("n_fine must be strictly greater than n_coarse.")

    v_coarse = leisen_reimer_american_price(S, K, T, r, q, sigma, is_call=is_call, steps=n_coarse)
    v_fine = leisen_reimer_american_price(S, K, T, r, q, sigma, is_call=is_call, steps=n_fine)
    return (n_fine * v_fine - n_coarse * v_coarse) / (n_fine - n_coarse)
