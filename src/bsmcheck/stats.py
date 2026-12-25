"""Statistical helpers: Clopper-Pearson confidence intervals, LRE, and ULP metrics."""

from __future__ import annotations

import math
from typing import Any

import mpmath as mp
import numpy as np
from scipy.stats import beta as beta_dist


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval for k successes in n trials."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"k must be an integer, got {k!r}")
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError(f"n must be an integer, got {n!r}")
    if isinstance(alpha, bool) or not math.isfinite(alpha):
        raise ValueError(f"alpha must be a finite float in (0, 1), got {alpha!r}")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not (0 <= k <= n):
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    low = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(beta_dist.isf(alpha / 2.0, k + 1, n - k))
    return low, high


def compute_lre(approx: float, exact: mp.mpf | float, max_lre: float = 16.0) -> float:
    """Log Relative Error (significant decimal digits of agreement) in [0, max_lre].

    Defined as:
        LRE = -log10(|approx - exact| / |exact|)
    clamped to [0.0, max_lre]. Non-finite approximations return 0.0.
    """
    if isinstance(approx, bool) or isinstance(exact, bool) or isinstance(max_lre, bool):
        raise ValueError("Boolean inputs are not valid numeric values for compute_lre.")
    if not math.isfinite(max_lre) or max_lre <= 0.0:
        raise ValueError(f"max_lre must be finite and positive, got {max_lre!r}")
    if not math.isfinite(approx):
        return 0.0

    with mp.workdps(100):
        exact_mp = exact if isinstance(exact, mp.mpf) else mp.mpf(exact)
        if not mp.isfinite(exact_mp):
            raise ValueError("exact reference must be finite.")
        approx_mp = mp.mpf(approx)
        if exact_mp == 0:
            return max_lre if approx_mp == 0 else 0.0
        rel_err = abs(approx_mp - exact_mp) / abs(exact_mp)
        if rel_err == 0:
            return max_lre
        lre = float(-mp.log10(rel_err))
        if lre < 0.0:
            return 0.0
        if lre > max_lre:
            return max_lre
        return lre


def relative_error_mp(approx: float, exact: mp.mpf | float) -> float:
    """Relative error |approx - exact| / |exact| computed in high precision, returned as float."""
    if isinstance(approx, bool) or isinstance(exact, bool):
        raise ValueError("Boolean inputs are not valid numeric values for relative_error_mp.")
    if not math.isfinite(approx):
        return math.inf
    with mp.workdps(100):
        exact_mp = exact if isinstance(exact, mp.mpf) else mp.mpf(exact)
        if not mp.isfinite(exact_mp):
            raise ValueError("exact reference must be finite.")
        approx_mp = mp.mpf(approx)
        if exact_mp == 0:
            return 0.0 if approx_mp == 0 else math.inf
        return float(abs(approx_mp - exact_mp) / abs(exact_mp))


def _float64_to_ordered_int(x: float) -> int:
    """Map finite float64 to a monotonic signed integer preserving IEEE-754 ULP order."""
    val = np.float64(x)
    bits = int(val.view(np.int64))
    if bits < 0:
        return -((1 << 63) + bits)
    return bits


def ulp_distance(a: float, b: float) -> int | None:
    """Exact IEEE-754 float64 ULP distance between finite floats a and b.

    Returns None if either value is NaN or infinite.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        raise ValueError("Boolean inputs are not valid numeric values for ulp_distance.")
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    if a == b:
        return 0
    return abs(_float64_to_ordered_int(a) - _float64_to_ordered_int(b))


def summarize_array(values: list[float] | np.ndarray) -> dict[str, Any]:
    """Compute standard summary statistics for a non-empty array of finite floats."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {
            "count": int(arr.size),
            "finite_count": 0,
            "min": None,
            "p05": None,
            "median": None,
            "mean": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    max_abs = float(np.max(np.abs(finite)))
    if max_abs > 1e150:
        scaled = finite / max_abs
        p05 = float(np.percentile(scaled, 5)) * max_abs
        med = float(np.median(scaled)) * max_abs
        mean = float(np.mean(scaled)) * max_abs
        p95 = float(np.percentile(scaled, 95)) * max_abs
        p99 = float(np.percentile(scaled, 99)) * max_abs
    else:
        p05 = float(np.percentile(finite, 5))
        med = float(np.median(finite))
        mean = float(np.mean(finite))
        p95 = float(np.percentile(finite, 95))
        p99 = float(np.percentile(finite, 99))
    return {
        "count": int(arr.size),
        "finite_count": int(finite.size),
        "min": float(np.min(finite)),
        "p05": p05,
        "median": med,
        "mean": mean,
        "p95": p95,
        "p99": p99,
        "max": float(np.max(finite)),
    }
