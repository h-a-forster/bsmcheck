# Repository Guide

## Overview
`bsmcheck` is a self-contained arbitrary-precision numerical reference and differential audit suite for Black-76 and Black-Scholes-Merton (BSM) European options, implied volatility inversion, finite-difference vs. analytical vs. complex-step Greeks, and American option approximations.

## Layout
- `src/bsmcheck/` — core library:
  - `oracle.py` — 80+ digit `mpmath` reference oracle (Black-76 & BSM pricing, 1st/2nd/3rd-order analytical Greeks, certified high-precision implied volatility inversion)
  - `pricing.py` — float64 naive (`scipy.stats.norm.cdf`) vs. tail-stabilized (`erfc`/`erfcx`, OTM-anchored put-call parity) pricers and LRE/ULP diagnostics
  - `iv.py` — float64 implied volatility solvers (naive Newton-Raphson, `scipy.optimize.brentq`, Halley/Householder with asymptotic initial guess, and log-price transformed asymptotic-branch Halley solver)
  - `greeks.py` — analytical, central finite-difference, and complex-step float64 Greeks for BSM (arbitrary-precision BSM & Black-76 Greeks live in `oracle.py`)
  - `american.py` — American option pricers: Barone-Adesi-Whaley (1987), Bjerksund-Stensland (2002), CRR binomial tree, Leisen-Reimer (1996) Peizer-Pratt binomial tree, and Richardson-extrapolated Leisen-Reimer benchmark
  - `stats.py` — exact Clopper-Pearson binomial confidence intervals and summary metrics
- `scripts/` — reproducible audit runners, figure generator, and report parity verifier
- `tests/` — pytest suite verifying oracle precision, float64 accuracy, solver invariants, Greeks, and American models
- `results/` — JSON/CSV audit artifacts and 300 DPI figures (`results/figures/`)
- `REPORT.md` — full technical audit report (all headline numbers verified against `results/audit_summary.json`)

## Verification Commands
```bash
pytest
ruff check src tests scripts
python scripts/run_audits.py
python scripts/generate_figures.py
python scripts/verify_report_parity.py
```

## Key Invariants
1. **Oracle precision**: `oracle.py` evaluates internally at `dps >= 100` (returning 80+ certified decimal digits). Analytical Greeks are verified against 80-digit central differences to `< 1e-40` relative error, and oracle IV satisfies `|price(sigma*) - target| / max(target, scale) < 1e-35`.
2. **Pricing stabilization**: The tail-stabilized pricer computes the out-of-the-money (OTM) option directly using `scipy.special.erfc` / `erfcx` (avoiding `1 - Phi(x)` and `F*Phi(d1) - K*Phi(d2)` cancellation) and recovers the in-the-money (ITM) option via exact discounted put-call parity.
3. **Zero-copy parity**: Every numeric headline in `REPORT.md` and `README.md` is checked programmatically against `results/audit_summary.json` by `scripts/verify_report_parity.py`.
4. **Determinism**: All benchmark grids and stress samples use fixed explicit `numpy.random.default_rng` seeds.

## Known Numerical Traps
- `scipy.stats.norm.cdf(x)` loses all precision for `x > 8.3` when computing `1 - norm.cdf(x)` and underflows to `0.0` for `x < -38.5`.
- Complex-step differentiation `Im(f(x + i*h)) / h` requires analytic continuation of `erfc` (`scipy.special.erfc` supports complex inputs) and cannot be blindly applied to `abs()` or real-only `norm.cdf`; moreover, second-order complex-step formulas (`2*(f(x) - Re(f(x + i*h))) / h^2`) still suffer subtractive cancellation for tiny `h`, whereas differentiating the analytic first derivative via complex step (`Im(f'(x + i*h)) / h`) avoids cancellation completely.
- Bjerksund-Stensland (2002) handles American calls natively and prices American puts via the exact put-call transformation `P_am(S, K, T, r, q, sigma) = C_am(K, S, T, q, r, sigma)`. Barone-Adesi-Whaley (1987) uses its standard direct call and put formulations (which differ by 1-10 bps from put-call symmetry because `K(T) = 1 - exp(-r*T)` depends on `r` rather than `q`).
- For American calls with `q <= 0` and `q <= r`, early exercise is never optimal (`C_am = C_eu`); when `r < 0` or `q > 0`, early exercise can have positive value (note that in Bjerksund-Stensland 2002, when `r < 0` and `beta <= 1.0` — e.g. `-0.5*sigma^2 <= r < 0` with `q = 0` — no finite perpetual trigger `B_inf` exists and BS2002 reduces to `max(C_eu, S - K)`).
