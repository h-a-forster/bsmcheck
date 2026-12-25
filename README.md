# bsmcheck

**Arbitrary-precision (80+ digit) numerical certifier and differential audit suite for Black-76/BSM option pricing, implied volatility inversion, Greeks, and American option approximations.**

---

## In plain English

Standard computers represent decimal numbers with about 16 digits of precision (`float64`). In everyday arithmetic that is plenty, but financial option formulas routinely subtract two nearly identical numbers, divide by tiny sensitivities near expiration, or run iterative root-finders across steep tail probabilities. When that happens, standard textbook formulas silently lose half their digits, return wildly wrong risk numbers, or fail to converge altogether — often without raising a single error.

**Why this matters:** Option prices, implied volatilities, and risk sensitivities ("Greeks") drive hedging, margining, and risk limits across derivatives desks and clearinghouses. A subtle rounding bug in a deep out-of-the-money wing or ten minutes before expiration can turn a hedge sensitivity into pure noise or leave an automated volatility surface fitter with missing strikes.

**Four key takeaways from auditing 15,540+ contracts against an 80+ digit mathematical oracle:**

1. **Textbook Black-Scholes pricing loses up to 9 of 16 digits in short-expiry and low-volatility regimes** (`34,204.5` median ULP error vs. `3.0` ULPs for our tail-stabilized `erfc`/`erfcx` pricer — an 11,400x reduction in rounding error).
2. **Textbook Newton-Raphson implied volatility inversion fails on 45.20% of stress contracts** (`72.17%` in deep out-of-the-money wings and `68.50%` near expiry), whereas our two-branch log-price Halley solver achieves **0.00% failures** (`0 / 12,000`) while running **19.3x faster** (`75.1 µs` median latency).
3. **Bump-and-reprice (finite-difference) Greeks break down on higher-order risk near expiration:** ten minutes before expiry at-the-money, central finite differences cannot beat 5 digits of accuracy for Vanna or Volga at *any* bump size and explode by millions of percent at tiny bumps, while analytical and cancellation-free complex-step formulas hold ~16-digit precision across every step size.
4. **Closed-form American option approximations carry systematic bias on long-dated contracts:** Barone-Adesi-Whaley (1987) averages `11.34 bps` error (up to `112.53 bps`), Bjerksund-Stensland (2002) halves that to `5.24 bps` with a strict negative lower-bound bias, and binomial trees (`CRR`/`Leisen-Reimer`) cut error below `0.4 bps` at ~8 ms per contract.

<details>
<summary>Key terms (plain English)</summary>

- **Catastrophic cancellation:** Losing most of a number's accurate digits when subtracting two nearly equal floating-point values.
- **Implied volatility (IV):** The market's consensus volatility backed out by running an option pricing formula in reverse until it matches a traded price.
- **Greeks (Delta, Gamma, Vega, Vanna, Volga):** Sensitivity numbers measuring how fast an option's price or risk changes when the underlying price, volatility, or time moves.
- **Bump-and-reprice (finite differences):** Estimating a Greek by nudging an input slightly up and down, repricing the option, and dividing the difference by the nudge size.
- **Complex-step differentiation:** A mathematical trick that nudges an input by a tiny imaginary number (`i * h`) so derivatives can be read from the imaginary part without subtracting two close numbers.
- **American option:** An option that can be exercised on any day up to expiration, making its fair price harder to compute than a European option that only exercises at expiry.

</details>

---

## Technical Overview

`bsmcheck` pairs a **110-digit internal (`80+` certified digit) `mpmath` reference oracle** (`src/bsmcheck/oracle.py`) with four reproducible float64 differential audits:

| Audit | Scope | Headline Result | Report & Figure |
| :--- | :--- | :--- | :--- |
| **1. Pricing LRE Census** | 3,000 BSM contracts across 6 regimes (+ 200 Black-76) | Naive `norm.cdf` drops to `11.22` median LRE (`6.90` min, `34,204.5` median ULP) in low `σ√T`; stabilized `erfc`/`erfcx` holds `15.32` median LRE (`12.22` min, `3.0` median ULP) | [Audit 1](REPORT.md#audit-1-pricing-lre--catastrophic-cancellation-census) · [Fig 1](results/figures/fig1_pricing_lre_census.png) |
| **2. IV Inversion Shootout** | 12,000 stress points (4 strata × 3,000) across 4 solvers | Naive Newton fails `45.20%` (`95% CI [44.31%, 46.10%]`); `Log-Halley Branch` achieves `0.00%` failures (`[0.00%, 0.03%]`), `15.91` median LRE, `75.1 µs` median (`476.7 µs` p99) | [Audit 2](REPORT.md#audit-2-implied-volatility-inversion-shootout) · [Fig 2](results/figures/fig2_iv_inversion_shootout.png) |
| **3. Greeks Bump Sweep** | 45 bump sizes `h ∈ [1e-12, 1e-1]` across 3 regimes | At ATM pin (`T = 10 min`), FD best Vanna/Volga error stalls at `1.7e-5` / `1.1e-5` (exploding to `9.97e5` / `3.49e12` at `h = 1e-11`), while complex-step holds `4.5e-17` / `3.1e-16` | [Audit 3](REPORT.md#audit-3-bump-and-reprice-fd-vs-analytical-vs-complex-step-greeks) · [Fig 3](results/figures/fig3_greeks_bump_vcurves.png) |
| **4. American Option Audit** | 540 puts & dividend calls vs. Richardson LR (`2001/4001`) | BAW MAE `11.34 bps` (max `112.53 bps`), BS2002 MAE `5.24 bps` (strict `-5.24 bps` bias), CRR-500 `0.23 bps`, LR-501 `0.36 bps` (LR beats CRR ~2x on `T ≤ 2y`) | [Audit 4](REPORT.md#audit-4-american-option-pricing-accuracy-audit) · [Fig 4](results/figures/fig4_american_pareto.png) |

See [REPORT.md](REPORT.md) for the complete mathematical formulations, full statistical tables with Clopper-Pearson 95% confidence intervals, and engineering recommendations.

---

## Visual Summary

| Audit 1 — Pricing LRE & Cancellation | Audit 2 — Implied Volatility Shootout |
| :---: | :---: |
| ![Pricing LRE Census](results/figures/fig1_pricing_lre_census.png) | ![IV Shootout](results/figures/fig2_iv_inversion_shootout.png) |

| Audit 3 — Greeks Truncation vs. Cancellation | Audit 4 — American Speed–Accuracy Pareto |
| :---: | :---: |
| ![Greeks V-Curves](results/figures/fig3_greeks_bump_vcurves.png) | ![American Pareto](results/figures/fig4_american_pareto.png) |

---

## Quick Start

```bash
pip install -e ".[dev]"
```

```python
from bsmcheck.oracle import oracle_bsm_greeks, oracle_implied_vol
from bsmcheck.pricing import stabilized_bsm_price
from bsmcheck.iv import iv_log_halley_branch
from bsmcheck.american import bs2002_american_price, richardson_lr_american_price

# 1. 80+ digit certified price & 1st/2nd/3rd-order analytical Greeks
g = oracle_bsm_greeks(S=100.0, K=105.0, T=0.5, r=0.04, q=0.01, sigma=0.25, is_call=True)

# 2. Tail-stabilized float64 pricing & two-branch log-Halley IV inversion
p = stabilized_bsm_price(100.0, 450.0, 0.25, 0.02, 0.0, 0.30, is_call=True)
iv_res = iv_log_halley_branch(p, 100.0, 450.0, 0.25, 0.02, 0.0, is_call=True)

# 3. American option comparison vs. Richardson-extrapolated Leisen-Reimer
p_bs02 = bs2002_american_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.25, is_call=False)
p_ref = richardson_lr_american_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.25, is_call=False)
```

---

## Reproducing All Audits, Figures & Verification

```bash
pytest
ruff check src tests scripts
python scripts/run_audits.py
python scripts/generate_figures.py
python scripts/verify_report_parity.py
```

All benchmark grids use fixed `numpy.random.default_rng` seeds. `scripts/verify_report_parity.py` programmatically checks that every headline number in `REPORT.md` and `README.md` matches `results/audit_summary.json` with zero drift.

## License

MIT License — see [LICENSE](LICENSE).
