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


def _bvn_tail_integral_pos(a: float, b: float, r: float) -> float:
    """Genz (2004) asymptotic + Gauss-Legendre tail integral Phi(min(a,b)) - M(a,b;r) for r in (0.925, 1)."""
    h, k = -a, -b
    hk = h * k
    ass = (1.0 - r) * (1.0 + r)
    a_val = math.sqrt(ass)
    bs = (h - k) ** 2
    c = (4.0 - hk) / 8.0
    d = (12.0 - hk) / 16.0
    bvn = 0.0
    asr = -(bs / ass + hk) / 2.0
    if asr > -700.0:
        b_val = math.sqrt(bs)
        exp_asr = math.exp(asr)
        bvn = a_val * exp_asr * (
            1.0 - c * (bs - ass) * (1.0 - d * bs / 5.0) / 3.0 + c * d * ass * ass / 5.0
        )
        # exp(-hk/2) * Phi(-b_val / a_val) = 0.5 * exp(asr) * erfcx(b_val / (a_val * sqrt(2)))
        bvn -= 0.5 * exp_asr * float(erfcx(b_val / (a_val * _SQRT_2))) * _SQRT_2PI * b_val * (
            1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0
        )

    xs = (a_val * _GL_U) ** 2
    rs = np.sqrt(1.0 - xs)
    asr_vec = -(bs / xs + hk) / 2.0
    ep_exp = -(bs / xs + 2.0 * hk / (1.0 + rs)) / 2.0
    mask = (asr_vec > -700.0) | (ep_exp > -700.0)
    if np.any(mask):
        xs_m = xs[mask]
        rs_m = rs[mask]
        asr_m = asr_vec[mask]
        ep_m = ep_exp[mask]
        sp = 1.0 + c * xs_m * (1.0 + d * xs_m)
        term = np.exp(ep_m) / rs_m - np.exp(asr_m) * sp
        bvn += float(a_val * np.dot(_GL_WU[mask], term))
    return max(bvn / (2.0 * math.pi), 0.0)


def bvn_cdf(a: float, b: float, rho: float) -> float:
    """Fast, accurate (~1e-15) standard bivariate normal CDF P(X <= a, Y <= b; corr=rho).

    Uses Plackett's differential identity integrated over theta = arcsin(r) via 24-point
    Gauss-Legendre quadrature for |rho| <= 0.925, and Genz (2004) Section 2.4 asymptotic
    integration-by-parts decomposition with erfcx stabilization for |rho| > 0.925.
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

    if abs(rho) <= 0.925:
        asr = math.asin(rho)
        sn = np.sin(asr * _GL_U)
        one_m_s2 = 1.0 - sn * sn
        expo = -(a * a + b * b - 2.0 * a * b * sn) / (2.0 * one_m_s2)
        val = _ncdf(a) * _ncdf(b) + float((asr / (2.0 * math.pi)) * np.dot(_GL_WU, np.exp(expo)))
        return min(max(val, 0.0), 1.0)

    if rho > 0.0:
        return min(max(_ncdf(min(a, b)) - _bvn_tail_integral_pos(a, b, rho), 0.0), 1.0)

    # rho < -0.925: M(a, b; rho) = Phi(a) - M(a, -b; |rho|) = Phi(a) - Phi(min(a, -b)) + tail
    tail = _bvn_tail_integral_pos(a, -b, -rho)
    if a <= -b:
        return min(max(tail, 0.0), 1.0)
    if a > 0.0 and -b > 0.0:
        diff = 0.5 * float(erfc(-b / _SQRT_2) - erfc(a / _SQRT_2))
    else:
        diff = _ncdf(a) - _ncdf(-b)
    return min(max(diff + tail, 0.0), 1.0)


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
        return max(eu, S - K)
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
        return max(eu, K - S)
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
    if b >= r and r >= 0.0:
        return eu

    sig2 = sigma * sigma
    disc = (b / sig2 - 0.5) ** 2 + 2.0 * r / sig2
    if disc < 0.0:
        return max(eu, S - K)
    beta = (0.5 - b / sig2) + math.sqrt(disc)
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
        return max(eu, S - K)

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
    d = growth * ((1.0 - p_prime) / (1.0 - p))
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
