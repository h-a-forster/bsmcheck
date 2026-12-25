"""Implied volatility inversion algorithms for Black-76 and BSM options.

Implements four distinct float64 solvers for differential benchmarking:
1. `iv_newton_naive`: textbook unbracketed Newton-Raphson with naive `norm.cdf` pricer.
2. `iv_brentq`: safeguarded `scipy.optimize.brentq` using stabilized pricer.
3. `iv_halley_rational`: safeguarded third-order Halley solver on raw stabilized price with
   asymptotic/inflection-point initial guess.
4. `iv_log_halley_branch`: two-branch normalized Black solver using underflow-free log-price
   Halley/Householder updates on the lower branch and complementary-log/direct Halley on the
   upper branch, with exact closed-form ATM solution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from scipy.optimize import brentq
from scipy.special import erfcinv, erfcx, erfinv
from scipy.stats import norm

from bsmcheck.pricing import (
    _geom_mean,
    _safe_discounted,
    _stabilized_bsm_intrinsic,
    _stable_log_ratio,
    naive_black76_price,
    normalized_black_otm_float64,
    normalized_black_otm_log_and_ratio,
    stabilized_black76_price,
    stabilized_bsm_price,
)

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_INV_SQRT_2PI = 1.0 / _SQRT_2PI


@dataclass(frozen=True)
class IVResult:
    """Result of an implied volatility inversion attempt."""

    iv: float
    converged: bool
    iterations: int
    reason: str = "ok"


def _validate_solver_params(tol: float, max_iter: int, *, allow_zero_tol: bool = False) -> None:
    if isinstance(tol, bool) or not math.isfinite(tol):
        raise ValueError("invalid_solver_params")
    if ((tol < 0.0) if allow_zero_tol else (tol <= 0.0)) or tol >= 1.0:
        raise ValueError("invalid_solver_params")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("invalid_solver_params")


def _prepare_forward_and_otm(
    target_price: float,
    S_or_F: float,
    K: float,
    T: float,
    r: float,
    q: float,
    is_call: bool,
    model: Literal["bsm", "black76"],
) -> tuple[float, float, float, float, float, float, float]:
    """Return (F, df, abs_x, beta_target, log_beta_target, rem_target, scale) or raise ValueError."""
    if model not in ("bsm", "black76"):
        raise ValueError(f"Unknown model {model!r}; expected 'bsm' or 'black76'.")
    if not isinstance(is_call, bool):
        raise ValueError("is_call must be a bool.")
    for name, val in (
        ("target_price", target_price),
        ("S_or_F", S_or_F),
        ("K", K),
        ("T", T),
        ("r", r),
        ("q", q),
    ):
        if isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"{name} must be a finite real number.")
    if S_or_F <= 0.0 or K <= 0.0 or T <= 0.0:
        raise ValueError("Underlying, strike K, and expiry T must be positive.")

    try:
        df = math.exp(-r * T)
    except OverflowError as exc:
        raise ValueError("Overflow in forward or discount factor.") from exc

    if model == "bsm":
        x = _stable_log_ratio(S_or_F, K) + (r - q) * T
        S_disc, log_S_disc = _safe_discounted(S_or_F, q, T)
        K_disc, log_K_disc = _safe_discounted(K, r, T)
        try:
            F = S_or_F * math.exp((r - q) * T)
        except OverflowError as exc:
            raise ValueError("Overflow in forward or discount factor.") from exc
        intrinsic = _stabilized_bsm_intrinsic(S_disc, K_disc, x, is_call)
        upper = S_disc if is_call else K_disc
        disc_scale = _geom_mean(S_disc, K_disc) if (math.isfinite(S_disc) and math.isfinite(K_disc)) else math.inf
        log_disc_scale = 0.5 * (log_S_disc + log_K_disc)
    else:
        F = S_or_F
        x = _stable_log_ratio(F, K)
        K_disc = df * K
        F_disc = df * F
        intrinsic = df * (max(F - K, 0.0) if is_call else max(K - F, 0.0))
        upper = F_disc if is_call else K_disc
        disc_scale = df * _geom_mean(F, K)
        log_disc_scale = -r * T + 0.5 * (math.log(F) + math.log(K))

    if not (
        math.isfinite(F)
        and math.isfinite(df)
        and df > 0.0
        and F > 0.0
        and math.isfinite(intrinsic)
        and math.isfinite(upper)
        and math.isfinite(disc_scale)
        and disc_scale > 0.0
    ):
        raise ValueError("Overflow in forward or discount factor.")
    if target_price <= intrinsic or target_price >= upper:
        raise ValueError("Target price is outside strict no-arbitrage bounds.")

    otm_disc = target_price - intrinsic
    scale = _geom_mean(F, K)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError("Overflow in forward or discount factor.")
    beta_target = otm_disc / disc_scale
    # Full 53-bit log(beta_target) in normal range; underflow-free log arithmetic for subnormals
    if beta_target > 1e-290:
        log_beta_target = math.log(beta_target)
    else:
        log_beta_target = math.log(otm_disc) - log_disc_scale
    # Cancellation-free upper-bound gap (beta_max - beta_target) = (upper - target_price) / disc_scale
    rem_target = (upper - target_price) / disc_scale
    return F, df, abs(x), beta_target, log_beta_target, rem_target, scale


def iv_newton_naive(
    target_price: float,
    S_or_F: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    is_call: bool = True,
    model: Literal["bsm", "black76"] = "bsm",
    initial_guess: float = 0.25,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> IVResult:
    """Textbook unbracketed Newton-Raphson solver using naive norm.cdf pricer."""
    try:
        _validate_solver_params(tol, max_iter)
        if isinstance(initial_guess, bool) or not math.isfinite(initial_guess) or initial_guess <= 0.0:
            raise ValueError("invalid_solver_params")
        F, df, _, _, _, _, _ = _prepare_forward_and_otm(target_price, S_or_F, K, T, r, q, is_call, model)
    except ValueError as exc:
        return IVResult(math.nan, False, 0, str(exc))

    sigma = initial_guess
    sqrt_t = math.sqrt(T)
    ln_fk = _stable_log_ratio(F, K)

    for it in range(1, max_iter + 1):
        if not math.isfinite(sigma) or sigma <= 0.0 or sigma > 1e4:
            return IVResult(math.nan, False, it, "diverged_out_of_domain")
        price = naive_black76_price(F, K, T, r, sigma, is_call=is_call)
        diff = price - target_price
        if abs(diff) <= tol * target_price:
            return IVResult(sigma, True, it, "ok")

        s = sigma * sqrt_t
        d1 = (ln_fk + 0.5 * s * s) / s
        vega = df * F * float(norm.pdf(d1)) * sqrt_t
        if not math.isfinite(vega) or vega <= 1e-300:
            return IVResult(math.nan, False, it, "zero_vega_underflow")

        step = diff / vega
        sigma_next = sigma - step
        if not math.isfinite(sigma_next) or sigma_next <= 0.0:
            return IVResult(math.nan, False, it, "non_positive_step")
        if abs(step) <= tol * sigma:
            final_price = naive_black76_price(F, K, T, r, sigma_next, is_call=is_call)
            if abs(final_price - target_price) <= 1e-8 * target_price:
                return IVResult(sigma_next, True, it, "ok")
        sigma = sigma_next

    return IVResult(math.nan, False, max_iter, "max_iter_exceeded")


def iv_brentq(
    target_price: float,
    S_or_F: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    is_call: bool = True,
    model: Literal["bsm", "black76"] = "bsm",
    xtol: float = 1e-13,
    rtol: float = 1e-13,
    max_iter: int = 200,
) -> IVResult:
    """Safeguarded Brent root-finder (`scipy.optimize.brentq`) on raw stabilized price."""
    try:
        _validate_solver_params(xtol, max_iter, allow_zero_tol=True)
        _validate_solver_params(rtol, max_iter)
        F, _, _, _, _, _, _ = _prepare_forward_and_otm(target_price, S_or_F, K, T, r, q, is_call, model)
    except ValueError as exc:
        return IVResult(math.nan, False, 0, str(exc))

    def obj(sig: float) -> float:
        if model == "bsm":
            return stabilized_bsm_price(S_or_F, K, T, r, q, sig, is_call=is_call) - target_price
        return stabilized_black76_price(F, K, T, r, sig, is_call=is_call) - target_price

    inv_sqrt_t = 1.0 / math.sqrt(T)
    lo = min(1e-9, 1e-9 * inv_sqrt_t)
    hi = max(5.0, 5.0 * inv_sqrt_t)
    max_hi = max(200.0, 200.0 * inv_sqrt_t)
    try:
        f_lo = obj(lo)
        while f_lo > 0.0 and lo > 1e-300:
            lo *= 0.1
            f_lo = obj(lo)
        f_hi = obj(hi)
        while f_hi < 0.0 and hi < max_hi:
            hi *= 2.0
            f_hi = obj(hi)
    except (ValueError, OverflowError) as exc:
        return IVResult(math.nan, False, 0, str(exc))

    if f_lo == 0.0:
        return IVResult(lo, True, 1, "ok")
    if f_hi == 0.0:
        return IVResult(hi, True, 1, "ok")
    if f_lo * f_hi > 0.0:
        return IVResult(math.nan, False, 0, "bracket_failed")

    eff_xtol = min(xtol, max(lo * rtol, 1e-300)) if xtol > 0.0 else max(lo * rtol, 1e-300)
    try:
        root, info = brentq(obj, lo, hi, xtol=eff_xtol, rtol=rtol, maxiter=max_iter, full_output=True)
        return IVResult(float(root), bool(info.converged), int(info.iterations), "ok")
    except (ValueError, RuntimeError) as exc:
        return IVResult(math.nan, False, max_iter, str(exc))


def _initial_s_guess_raw(abs_x: float, beta_target: float) -> float:
    """Asymptotic + inflection-point initial guess for total volatility s = sigma * sqrt(T)."""
    if abs_x == 0.0:
        if beta_target >= 0.999999999999999:
            return 2.0 * _SQRT_2 * float(erfcinv(max(1.0 - beta_target, 1e-300)))
        return 2.0 * _SQRT_2 * float(erfinv(beta_target))

    s_inflect = math.sqrt(2.0 * abs_x)
    beta_c = normalized_black_otm_float64(abs_x, s_inflect)
    if beta_target <= beta_c:
        if beta_target > 0.0:
            # Asymptotic lower-wing estimate from beta ~ s^3/(sqrt(2pi)*x^2) * exp(-x^2/(2s^2))
            u = -2.0 * math.log(max(beta_target * _SQRT_2PI, 1e-300))
            denom = max(u - 1.5 * math.log(max(u, 1.0)), 0.25)
            s_est = abs_x / math.sqrt(denom)
            return min(max(s_est, 1e-300), s_inflect)
        return 0.5 * s_inflect

    # Upper branch: approach beta_max = exp(-abs_x / 2)
    beta_max = math.exp(-0.5 * abs_x)
    rem = max(beta_max - beta_target, 1e-300)
    # As s -> inf, beta_max - beta ~ 2*exp(-abs_x/2)*Phi(-s/2) -> s ~ 2*sqrt(2)*erfcinv(...)
    arg = min(max(rem / beta_max, 1e-300), 1.0)
    s_est = 2.0 * _SQRT_2 * float(erfcinv(arg))
    return max(s_est, s_inflect)


def iv_halley_rational(
    target_price: float,
    S_or_F: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    is_call: bool = True,
    model: Literal["bsm", "black76"] = "bsm",
    tol: float = 1e-13,
    max_iter: int = 80,
) -> IVResult:
    """Safeguarded third-order Halley solver on raw normalized stabilized OTM price."""
    try:
        _validate_solver_params(tol, max_iter)
        _, _, abs_x, beta_target, log_beta_target, rem_target, _ = _prepare_forward_and_otm(
            target_price, S_or_F, K, T, r, q, is_call, model
        )
    except ValueError as exc:
        return IVResult(math.nan, False, 0, str(exc))

    sqrt_t = math.sqrt(T)
    if abs_x == 0.0:
        if beta_target > 0.5:
            s = 2.0 * _SQRT_2 * float(erfcinv(rem_target))
        elif beta_target < 1e-10:
            s = math.exp(log_beta_target + 0.5 * math.log(2.0 * math.pi))
        else:
            s = 2.0 * _SQRT_2 * float(erfinv(beta_target))
        iv_val = s / sqrt_t
        ok = math.isfinite(iv_val) and iv_val > 0.0
        return IVResult(iv_val if ok else math.nan, ok, 1, "ok" if ok else "iv_underflow")

    if beta_target <= 0.0:
        return IVResult(math.nan, False, 0, "beta_underflow")

    err_scale = min(beta_target, rem_target) if rem_target > 0.0 else beta_target
    s = _initial_s_guess_raw(abs_x, beta_target)
    s_lo = 0.0
    s_hi = math.inf

    for it in range(1, max_iter + 1):
        beta = normalized_black_otm_float64(abs_x, s)
        diff = beta - beta_target
        if diff < 0.0:
            s_lo = max(s_lo, s)
        else:
            s_hi = min(s_hi, s)

        if abs(diff) <= tol * err_scale:
            return IVResult(s / sqrt_t, True, it, "ok")
        if math.isfinite(s_hi) and s_lo > 0.0 and (s_hi - s_lo) <= tol * max(s, 1e-300):
            return IVResult(s / sqrt_t, True, it, "ok")

        expo = -0.5 * ((abs_x / s) ** 2 + 0.25 * s * s)
        if expo < -740.0:
            # Raw vega underflows in float64 -> step safely inside bracket
            s_next = 0.5 * (s_lo + s_hi) if math.isfinite(s_hi) else s * 2.0
            if s_next == s:
                return IVResult(math.nan, False, it, "vega_underflow")
            s = s_next
            continue

        vega = _INV_SQRT_2PI * math.exp(expo)
        if vega <= 1e-300:
            s_next = 0.5 * (s_lo + s_hi) if math.isfinite(s_hi) else s * 2.0
            if s_next == s:
                return IVResult(math.nan, False, it, "vega_underflow")
            s = s_next
            continue

        # Halley update: vega' / vega = (abs_x^2 / s^3 - s / 4) = d1*d2 / s
        ratio_f = diff / vega
        v_prime_over_v = (abs_x * abs_x) / (s * s * s) - 0.25 * s
        denom = 1.0 - 0.5 * ratio_f * v_prime_over_v
        step = ratio_f / denom if abs(denom) > 1e-12 else ratio_f
        s_next = s - step

        if abs(step) <= tol * max(s, 1e-300) and (
            abs(diff) <= 1e-6 * err_scale or (math.isfinite(s_hi) and s_lo > 0.0 and (s_hi - s_lo) <= 1e-6 * s)
        ):
            return IVResult(s_next / sqrt_t, True, it, "ok")

        if not (s_lo < s_next < s_hi):
            if math.isfinite(s_hi):
                s_next = 0.5 * (s_lo + s_hi)
            elif s_next <= 0.0:
                s_next = 0.5 * s
            else:
                s_next = s * 2.0

        s = s_next

    return IVResult(math.nan, False, max_iter, "max_iter_exceeded")


def iv_log_halley_branch(
    target_price: float,
    S_or_F: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    is_call: bool = True,
    model: Literal["bsm", "black76"] = "bsm",
    tol: float = 1e-14,
    max_iter: int = 60,
) -> IVResult:
    """Two-branch normalized Black implied volatility solver with log-price Halley updates.

    - Exact closed-form ATM (`abs_x == 0`) via `erfinv`/`erfcinv`.
    - Lower branch (`beta_target < beta_c`, below inflection point `s_c = sqrt(2*|x|)`):
      Solves `ln(beta(s)) = ln(beta_target)` using exact underflow-free `(log_beta, vega/beta)`
      and 3rd-order Halley updates. Remains accurate even when raw option prices are subnormal (~5e-324).
    - Upper branch (`beta_target >= beta_c`):
      Uses complementary log transform `ln(beta_max - beta(s))` near the upper asymptote and
      direct Halley near the inflection point, with strict bracket safeguarding.
    """
    try:
        _validate_solver_params(tol, max_iter)
        _, _, abs_x, beta_target, log_beta_target, rem_target, _ = _prepare_forward_and_otm(
            target_price, S_or_F, K, T, r, q, is_call, model
        )
    except ValueError as exc:
        return IVResult(math.nan, False, 0, str(exc))

    sqrt_t = math.sqrt(T)
    if abs_x == 0.0:
        if beta_target > 0.5:
            s = 2.0 * _SQRT_2 * float(erfcinv(rem_target))
        elif beta_target < 1e-10:
            s = math.exp(log_beta_target + 0.5 * math.log(2.0 * math.pi))
        else:
            s = 2.0 * _SQRT_2 * float(erfinv(beta_target))
        iv_val = s / sqrt_t
        ok = math.isfinite(iv_val) and iv_val > 0.0
        return IVResult(iv_val if ok else math.nan, ok, 1, "ok" if ok else "iv_underflow")

    s_c = math.sqrt(2.0 * abs_x)
    log_beta_c, _ = normalized_black_otm_log_and_ratio(abs_x, s_c)

    if log_beta_target <= log_beta_c:
        # LOWER BRANCH: g(s) = ln(beta(s)) - ln(beta_target), strictly increasing & concave
        s_lo = 0.0
        s_hi = s_c

        # Asymptotic lower-branch seed in log-space, guaranteed strictly inside (0, s_c)
        u = -2.0 * (log_beta_target + math.log(_SQRT_2PI))
        if u > 4.0:
            denom = max(u - 1.5 * math.log(u), 0.25)
            s = min(abs_x / math.sqrt(denom), 0.99 * s_c)
        else:
            s = 0.5 * s_c
        if not (0.0 < s < s_c):
            s = 0.5 * s_c

        log_beta = -math.inf
        for it in range(1, max_iter + 1):
            log_beta, g1 = normalized_black_otm_log_and_ratio(abs_x, s)
            g = log_beta - log_beta_target
            if g < 0.0:
                s_lo = max(s_lo, s)
            else:
                s_hi = min(s_hi, s)

            if abs(g) <= tol or (s_lo > 0.0 and (s_hi - s_lo) <= tol * max(s, 1e-300)):
                return IVResult(s / sqrt_t, True, it, "ok")

            if not math.isfinite(g1) or g1 <= 0.0:
                s = 0.5 * (s_lo + s_hi)
                continue

            # g'(s) = beta'/beta = g1
            # g''(s) / g'(s) = (beta''/beta') - g'(s) = (abs_x^2 / s^3 - s / 4) - g1
            g2_over_g1 = (abs_x * abs_x) / (s * s * s) - 0.25 * s - g1
            newton_step = g / g1
            denom = 1.0 - 0.5 * newton_step * g2_over_g1
            step = newton_step / denom if denom > 0.1 else newton_step
            s_next = s - step

            if abs(step) <= tol * max(s, 1e-300) and (
                abs(g) <= 1e-6 or (s_lo > 0.0 and (s_hi - s_lo) <= 1e-6 * s)
            ):
                return IVResult(s_next / sqrt_t, True, it, "ok")

            if not (s_lo < s_next < s_hi):
                s_next = 0.5 * (s_lo + s_hi)

            s = s_next

        conv = abs(log_beta - log_beta_target) <= 1e-10
        return IVResult(s / sqrt_t, conv, max_iter, "ok" if conv else "max_iter")

    # UPPER BRANCH: s >= s_c
    beta_max = math.exp(-0.5 * abs_x)
    if rem_target <= 0.0:
        return IVResult(math.nan, False, 0, "at_upper_bound")

    s_lo = s_c
    s_hi = math.inf
    arg = min(max(rem_target / beta_max, 1e-300), 1.0)
    s = max(2.0 * _SQRT_2 * float(erfcinv(arg)), s_c * 1.001)

    use_comp_log = rem_target < 0.5 * beta_max
    log_rem_target = math.log(rem_target) if use_comp_log else 0.0

    for it in range(1, max_iter + 1):
        h_val = abs_x / s
        t_val = 0.5 * s
        expo = -0.5 * (h_val * h_val + t_val * t_val)
        vega = _INV_SQRT_2PI * math.exp(expo) if expo > -740.0 else 0.0

        if use_comp_log:
            # beta_max - beta = 0.5 * exp(expo) * [erfcx((t-h)/sqrt2) + erfcx((h+t)/sqrt2)] for t > h
            if t_val >= h_val:
                rem_sum = float(erfcx((t_val - h_val) / _SQRT_2) + erfcx((h_val + t_val) / _SQRT_2))
                log_rem = expo + math.log(0.5 * rem_sum)
                # f(s) = -log_rem - (-log_rem_target) = log_rem_target - log_rem (strictly increasing in s)
                f = log_rem_target - log_rem
                # f'(s) = vega / rem = sqrt(2/pi) / rem_sum
                f1 = math.sqrt(2.0 / math.pi) / rem_sum
            else:
                beta = normalized_black_otm_float64(abs_x, s)
                rem = max(beta_max - beta, 1e-300)
                f = log_rem_target - math.log(rem)
                f1 = vega / rem

            if f < 0.0:
                s_lo = max(s_lo, s)
            else:
                s_hi = min(s_hi, s)

            if abs(f) <= tol or (math.isfinite(s_hi) and (s_hi - s_lo) <= tol * max(s, 1e-300)):
                return IVResult(s / sqrt_t, True, it, "ok")

            # f''(s) / f'(s) = (beta'' / beta') + f'(s)
            f2_over_f1 = (abs_x * abs_x) / (s * s * s) - 0.25 * s + f1
            newton_step = f / f1
            denom = 1.0 - 0.5 * newton_step * f2_over_f1
            step = newton_step / denom if denom > 0.1 else newton_step
            s_next = s - step
            res_ok = abs(f) <= 1e-6
        else:
            beta = normalized_black_otm_float64(abs_x, s)
            diff = beta - beta_target
            if diff < 0.0:
                s_lo = max(s_lo, s)
            else:
                s_hi = min(s_hi, s)

            if abs(diff) <= tol * beta_target or (
                math.isfinite(s_hi) and (s_hi - s_lo) <= tol * max(s, 1e-300)
            ):
                return IVResult(s / sqrt_t, True, it, "ok")

            if vega <= 1e-300:
                s_next = 0.5 * (s_lo + s_hi) if math.isfinite(s_hi) else s * 2.0
            else:
                newton_step = diff / vega
                v_prime_over_v = (abs_x * abs_x) / (s * s * s) - 0.25 * s
                denom = 1.0 - 0.5 * newton_step * v_prime_over_v
                step = newton_step / denom if denom > 0.1 else newton_step
                s_next = s - step
            res_ok = abs(diff) <= 1e-6 * beta_target

        if abs(s_next - s) <= tol * max(s, 1e-300) and (
            res_ok or (math.isfinite(s_hi) and (s_hi - s_lo) <= 1e-6 * s)
        ):
            return IVResult(s_next / sqrt_t, True, it, "ok")

        if not (s_lo < s_next < s_hi):
            s_next = 0.5 * (s_lo + s_hi) if math.isfinite(s_hi) else s * 2.0

        s = s_next

    return IVResult(s / sqrt_t, False, max_iter, "max_iter_exceeded")
