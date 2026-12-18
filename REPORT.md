# bsmcheck Technical Audit Report

**Arbitrary-Precision Numerical Certification and Differential Audit of Black-76/BSM Option Pricing, Implied Volatility Inversion, Greeks, and American Option Approximations**

---

## Executive Summary

Standard IEEE-754 `float64` implementations of textbook option-pricing formulas routinely encounter severe numerical degradation outside moderate moneyness and maturity regimes. `bsmcheck` certifies float64 pricing, implied volatility inversion, differentiation, and American option approximation algorithms against an **80+ certified decimal digit (`dps >= 110` internal) `mpmath` reference oracle** and a **Richardson-extrapolated Leisen-Reimer (`N = 2001/4001`)** American option benchmark.

Across four reproducible empirical audits totaling **15,540+ contract evaluations**:

1. **Pricing LRE Census (3,000 BSM + 200 Black-76 contracts):** Textbook `scipy.stats.norm.cdf` pricing loses up to **9.10 decimal digits** (`min LRE = 6.90`, median `11.22` LRE, median `34,204.5` ULPs) in the low-$\sigma\sqrt{T}$ regime ($10^{-6}$ to $10^{-3}$) and `502.5` median ULPs in ultra-short expiries ($1\text{ min}$ to $1\text{ hr}$). An OTM-anchored, `erfc`/`erfcx` and cancellation-free Gauss-Legendre stabilized pricer raises minimum LRE across all 3,000 contracts from `6.90` to **`12.22`**, overall median LRE from `14.37` to **`15.64`**, and slashes median ULP error in low-$\sigma\sqrt{T}$ from `34,204.5` to **`3.0` ULPs** (an **11,400x** reduction).
2. **Implied Volatility Inversion Shootout (12,000 stress points):** Textbook unbracketed Newton-Raphson fails on **`45.16%`** of contracts (`5,419 / 12,000`, 95% Clopper-Pearson CI `[44.27%, 46.05%]`), including **`72.17%`** in deep OTM wings and **`68.33%`** in ultra-short expiries. Our two-branch normalized Black solver (`log_halley_branch`) achieves **`0.00%` failures** (`0 / 12,000`, 95% CI `[0.00%, 0.03%]`), **`15.91` median LRE** (`15.38` p05), **`4` median iterations**, and the fastest latency of all four methods at **`56.1 µs` median** (`117.1 µs` p99) — **4.2x faster** than `scipy.optimize.brentq` (`235.9 µs`) and **13.6x faster** than naive Newton (`760.4 µs`).
3. **Greeks Differentiation Audit (45 bump sizes $h \in [10^{-12}, 10^{-1}]$):** In an ATM pin scenario ($T = 10\text{ min}$), central finite differences cannot beat **`1.1e-5`** relative error on Vanna or Volga at *any* bump size, degrade to **`1.96%` / `5.69%`** error at standard $h = 10^{-4}$, and explode to **`9.97e5`** / **`3.49e12`** at $h = 10^{-11}$. Naive price-only second-order complex step (`2*(V(x) - Re(V(x+ih)))/h^2`) likewise hits **`100%` error (`1.0`)** at $h = 10^{-11}$. Differentiating analytic first derivatives via complex step eliminates cancellation completely, holding **`5.9e-18`** (Gamma), **`4.5e-17`** (Vanna), and **`3.1e-16`** (Volga) at $h = 10^{-11}$.
4. **American Option Accuracy Audit (540 contracts vs. Richardson LR `2001/4001`):** Reference uncertainty is certified at `0.024 bps` median (`0.31 bps` max). Barone-Adesi-Whaley (1987) is fastest (`72.0 µs`) but exhibits two-sided errors averaging **`11.34 bps` MAE** (max **`112.53 bps`**, **`51.1%`** exceeding 5 bps). Bjerksund-Stensland (2002) (`309.8 µs`) halves MAE to **`5.27 bps`** (max **`79.71 bps`**) with an exact negative lower-bound bias (**`-5.27 bps` mean bias**). Binomial trees cut MAE below `2 bps` (`CRR-100`: `1.27 bps` at `890 µs`; `LR-101`: `1.85 bps` at `886 µs`) and below `0.4 bps` at 500 steps (`CRR-500`: `0.23 bps` at `5,226 µs`; `LR-501`: `0.36 bps` at `5,187 µs`), revealing a nuanced regime split where Leisen-Reimer outperforms CRR by ~2x on standard $T \le 2\text{ yr}$ contracts while CRR avoids LR's strike-centering negative bias on long-dated high-carry contracts.

---

## Methodology & Certified Reference Oracle

### 80+ Digit `mpmath` Oracle (`src/bsmcheck/oracle.py`)
- **Internal precision:** All oracle evaluations execute inside `mpmath.workdps(dps)` with `dps >= 110` (and `dps = 130–150` for differentiation checks), preserving exact IEEE-754 `float64` binary values via `mpmath.mpf(x)` so float64 algorithms are audited on bit-identical inputs.
- **Analytical Greeks certification:** All 10 analytical Greeks (`delta`, `gamma`, `vega`, `theta`, `rho`, `vanna`, `volga`, `charm`, `speed`, `zomma`) for both BSM (with continuous dividend yield $q$ and signed $r$) and Black-76 (holding forward $F$ fixed, where $\rho_{\text{B76}} = -T V$) are verified by `tests/test_oracle.py` against 150-digit central differences to **`< 1e-40`** relative error.
- **Certified implied volatility:** `oracle_implied_vol` solves $\ln \beta(s) = \ln \beta_{\text{target}}$ in normalized OTM space using bracket-safeguarded Newton-Raphson, verified to **`< 1e-50`** relative IV error even on deep OTM options with prices below $10^{-130}$.
- **Metrics & uncertainty:** Accuracy is measured via Log Relative Error $\text{LRE} = \operatorname{clip}(-\log_{10}(|\hat{y} - y| / |y|), 0, 16)$ and exact IEEE-754 `ulp_distance`. All failure and exceedance rates include exact two-sided **Clopper-Pearson 95% binomial confidence intervals** (`src/bsmcheck/stats.py`). Every experiment uses fixed `numpy.random.default_rng` seeds (`202601`, `202602`, `202604`).

---

## Audit 1: Pricing LRE & Catastrophic Cancellation Census

### Experimental Design
We compare:
- **Naive float64 (`naive_bsm_price`):** Textbook $S e^{-qT}\Phi(d_1) - K e^{-rT}\Phi(d_2)$ (and $K e^{-rT}\Phi(-d_2) - S e^{-qT}\Phi(-d_1)$ for puts) using `scipy.stats.norm.cdf`.
- **Tail-stabilized OTM-anchored (`stabilized_bsm_price`):** Computes $\ln(F/K)$ via `log1p` near ATM, evaluates the normalized undiscounted OTM option $\beta(|x|, s) = \frac{1}{2}\exp(-\frac{h^2+t^2}{2})[\operatorname{erfcx}(z_1) - \operatorname{erfcx}(z_2)]$ via a strictly positive, cancellation-free 32-point Gauss-Legendre integral on $[0, 42/(z_1 + \sqrt{z_1^2+42})]$ whenever $z_2 - z_1$ is small, and recovers ITM options via exact discounted put-call parity using `expm1(x)`.

We evaluate **3,000 BSM contracts** (`500` per regime) across 6 stress regimes plus a **200-contract Black-76 check**.

### Results by Regime (`results/audit_summary.json`)

| Regime (`n = 500` each) | Naive Med LRE | Naive p05 LRE | Naive Min LRE | Naive Med ULP | Stabilized Med LRE | Stabilized p05 LRE | Stabilized Min LRE | Stabilized Med ULP | Mean Digits Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Normal** | 15.47 | 14.35 | 13.13 | 2.0 | 15.82 | 15.12 | 14.41 | 1.0 | +0.31 |
| **Deep Wings (`\|d1\| 5..12`)** | 15.37 | 12.07 | 11.51 | 3.5 | 15.46 | 13.76 | 13.40 | 2.0 | +0.72 |
| **Ultra-Short (`1 min..1 hr`)** | 13.12 | 10.24 | 9.51 | 502.5 | 15.63 | 13.96 | 13.47 | 2.0 | +2.58 |
| **Extreme Vol (`0.5%..500%`)** | 15.00 | 12.05 | 11.19 | 6.0 | 15.60 | 14.00 | 13.58 | 2.0 | +0.69 |
| **Low `σ√T` (`1e-6..1e-3`)** | 11.22 | 8.09 | 6.90 | 34,204.5 | 15.31 | 13.71 | 12.22 | 3.0 | +3.99 |
| **Signed Rates (`-5%..+15%`)** | 15.64 | 13.45 | 12.91 | 1.0 | 15.63 | 14.23 | 13.72 | 1.5 | +0.19 |
| **Overall (`N = 3,000`)** | **14.37** | **9.90** | **6.90** | — | **15.64** | **13.95** | **12.22** | — | **+1.41** |

- **Black-76 verification (`n = 200`):** Naive median LRE `14.48` (min `9.78`) vs. stabilized median LRE **`15.86`** (min **`13.65`**).
- **Silent-zero, NaN/Inf, severe loss (`<6` digits), and put-call parity violation rates:** Across all 3,000 contracts, both `naive` (written with `norm.cdf(-d)` rather than `1 - norm.cdf(d)`) and `stabilized` recorded **`0.00%`** (`0 / 3,000`, 95% CI `[0.00%, 0.12%]`) for silent zeros, NaNs, and `<6`-digit severe loss, because `scipy.stats.norm.cdf` delegates to `ndtr` (avoiding the `1 - Phi(x)` cliff at $x \approx 8.3$). Even with `ndtr`, however, direct subtraction $S e^{-qT}\Phi(d_1) - K e^{-rT}\Phi(d_2)$ cancels up to **9.1 digits** in low-$\sigma\sqrt{T}$ and **6.5 digits** in ultra-short expiries; in deep wings ($|d_1| \in [5, 12]$), the remaining ~2 digits lost by the stabilized pricer (`min LRE = 13.40`) reflect the irreducible float64 condition number $\kappa = d_1^2/2 \approx 72$ of $\exp(-d_1^2/2)$.

![Audit 1: Float64 BSM Pricing Accuracy vs. 110-Digit mpmath Oracle](results/figures/fig1_pricing_lre_census.png)

---

## Audit 2: Implied Volatility Inversion Shootout

### Experimental Design
We generate **12,000 OTM/ATM Black-76 stress contracts** (`3,000` each across `normal`, `deep_otm_wings` with $|d_1| \in [4.5, 12]$, `ultra_short_expiry` $T \in [1\text{ min}, 1\text{ day}]$, and `extreme_vol` $\sigma \in [0.5\%, 500\%]$) with float64 prices strictly inside representable no-arbitrage bounds (`> 1e-240`). A solve is counted as successful only if the solver reports convergence **and** $|\hat{\sigma} - \sigma_{\text{true}}| / \sigma_{\text{true}} < 10^{-6}$.

### Overall Shootout Results (`N = 12,000`)

| Solver | Failure Rate (`95% CI`) | Failures (`k / N`) | Median LRE | p05 LRE | Max Rel Price Residual | Median Iter | Median Latency (µs) | p99 Latency (µs) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naive Newton** | **45.16%** `[44.27%, 46.05%]` | 5,419 / 12,000 | 14.60 | 12.54 | `3.03e-10` | 6 | 760.4 | 9,537.7 |
| **SciPy `brentq`** | **0.00%** `[0.00%, 0.03%]` | 0 / 12,000 | 15.68 | 13.09 | `3.65e-10` | 18 | 235.9 | 655.4 |
| **Halley (Raw Price)** | **0.00%** `[0.00%, 0.03%]` | 0 / 12,000 | 15.94 | 14.78 | `1.01e-13` | 5 | 77.1 | 380.2 |
| **Log-Halley Branch** | **0.00%** `[0.00%, 0.03%]` | 0 / 12,000 | **15.91** | **15.38** | `1.35e-12` | **4** | **56.1** | **117.1** |

### Per-Stratum Failure Rate & Speed Breakdown

| Stratum (`n = 3,000` each) | Naive Newton Fail % | `brentq` Fail % / Med µs | Halley Raw Fail % / Med µs | Log-Halley Fail % / Med µs | Log-Halley Med Iter |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Normal** | 0.93% (`28/3,000`) | 0.00% / 111.1 µs | 0.00% / 69.8 µs | **0.00% / 56.6 µs** | 4 |
| **Deep OTM Wings** | 72.17% (`2,165/3,000`) | 0.00% / 264.8 µs | 0.00% / 70.5 µs | **0.00% / 44.9 µs** | 3 |
| **Ultra-Short Expiry** | 68.33% (`2,050/3,000`) | 0.00% / 247.6 µs | 0.00% / 105.6 µs | **0.00% / 65.1 µs** | 4 |
| **Extreme Vol** | 39.20% (`1,176/3,000`) | 0.00% / 236.1 µs | 0.00% / 71.1 µs | **0.00% / 55.0 µs** | 4 |

- **Naive Newton failure modes (`5,419` total):** `4,444` domain divergences ($\sigma > 10^4$), `658` zero-vega underflows, and `317` non-positive steps. Even on normal contracts, naive Newton fails `0.93%` of the time due to overshoot past the inflection point $s_c = \sqrt{2|x|}$.
- **Why `log_halley_branch` wins:** Transforming the lower branch ($\beta < \beta_c$) to $g(s) = \ln\beta(s)$ cancels the $\exp(-(h^2+t^2)/2)$ underflow factor analytically in $g'(s) = \beta'(s)/\beta(s)$, making the problem concave and converging in just **3 median iterations** in deep OTM wings (`44.9 µs` median) with the highest tail precision (**`15.38` p05 LRE**).
- **Direct 110-digit oracle IV cross-check (`n = 200` stratified points):** `log_halley_branch` agreed with `oracle_implied_vol` to **`15.84` median LRE** (`14.80` minimum LRE).
- **Deep ITM caveat:** Attempting to invert a float64 *deep ITM* price (where time value $< \epsilon_{\text{mach}} \cdot \text{intrinsic}$) is mathematically ill-posed in `float64`; production pipelines should always invert the liquid OTM leg and map ITM quotes via put-call parity.

![Audit 2: Implied Volatility Inversion Shootout Across 12,000 Stress Points](results/figures/fig2_iv_inversion_shootout.png)

---

## Audit 3: Bump-and-Reprice (FD) vs. Analytical vs. Complex-Step Greeks

### Experimental Design
We sweep **45 log-spaced relative bump sizes** $h \in [10^{-12}, 10^{-1}]$ across three scenarios against the 130-digit `oracle_bsm_greeks`:
1. **Normal (6M OTM Call):** $S=100, K=105, T=0.5, r=0.04, q=0.01, \sigma=0.25$
2. **ATM Pin ($T = 10\text{ min}$):** $S=100, K=100, T=10/525600, r=0.05, q=0.01, \sigma=0.20$
3. **Deep OTM Wing ($d_1 = -4.0$):** $S=100, K=165, T=0.25, r=0.03, q=0.01, \sigma=0.25$

### Relative Error Comparison vs. 130-Digit Oracle

| Scenario & Greek | Analytical `float64` | FD Best Err (`@ h*`) | FD Err `@ h=1e-4` | FD Err `@ h=1e-8` | FD Err `@ h=1e-11` | Complex-Step `@ h=1e-11` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Normal — Gamma** | `6.99e-17` | `4.18e-10` (`3.2e-5`) | `2.58e-08` | `1.13e-01` | `1.19e+05` | **`2.25e-16`** |
| **Normal — Vanna** | `1.04e-16` | `1.32e-08` (`3.2e-5`) | `4.74e-08` | `5.84e-03` | `2.01e+05` | **`1.11e-15`** |
| **Normal — Volga** | `4.28e-18` | `3.88e-08` (`3.2e-5`) | `9.25e-07` | `8.96e+01` | `8.86e+07` | **`3.88e-15`** |
| **ATM Pin — Gamma** | `5.87e-18` | `9.21e-10` (`3.2e-8`) | `1.09e-03` | `4.55e-06` | `5.17e-01` | **`5.87e-18`** |
| **ATM Pin — Vanna** | `2.04e-16` | `1.11e-05` (`1.8e-6`) | `1.96e-02` | `3.11e-03` | `9.97e+05` | **`4.55e-17`** |
| **ATM Pin — Volga** | `9.89e-17` | `1.14e-05` (`1.8e-3`) | `5.69e-02` | `6.99e+06` | `3.49e+12` | **`3.12e-16`** |
| **Deep OTM — Gamma** | `5.00e-17` | `2.41e-08` (`1.0e-5`) | `6.83e-07` | `3.04e-02` | `3.47e+04` | **`2.67e-16`** |
| **Deep OTM — Vanna** | `3.71e-17` | `7.65e-09` (`1.0e-5`) | `1.50e-06` | `1.19e-02` | `8.60e+02` | **`1.75e-16`** |
| **Deep OTM — Volga** | `2.43e-17` | `5.97e-09` (`3.2e-5`) | `9.83e-08` | `1.88e-02` | `1.00e+00` | **`2.43e-17`** |

### Key Numerical Findings
- **No universal FD bump size exists:** In the ATM Pin scenario, optimal $h^*$ shifts by **five orders of magnitude** across Greeks — from `3.2e-8` (Gamma) to `1.8e-6` (Vanna) to `1.8e-3` (Volga). A fixed desk bump of `h = 1e-4` introduces `0.11%` Gamma error, `1.96%` Vanna error, and `5.69%` Volga error near expiry; shrinking to `h = 1e-8` destroys Volga by `6.99e6` (six orders of magnitude).
- **The second-order complex-step pitfall:** Applying the pure scalar real-part formula $\Gamma \approx 2(V(S) - \operatorname{Re} V(S + i h_S)) / h_S^2$ still suffers $O(\epsilon/h^2)$ subtractive cancellation and reaches **`100%` error (`1.00`)** at $h = 10^{-11}$ across all three scenarios (Fig. 3A, magenta dash-dot curve). Evaluating complex-step on the analytic first derivative (`Im(Delta(S + i*h)) / h` for Gamma, `Im(Delta(sigma + i*h)) / h` for Vanna, `Im(Vega(sigma + i*h)) / h` for Volga) completely eliminates subtraction and matches analytical float64 precision (`1e-17`–`1e-15`).

![Audit 3: Truncation vs. Cancellation V-Curves — FD vs. Complex-Step vs. Analytical Greeks](results/figures/fig3_greeks_bump_vcurves.png)

---

## Audit 4: American Option Pricing Accuracy Audit

### Experimental Design
We evaluate **540 American option contracts** (`90` per sub-regime: standard/deep-ITM puts, long-dated high-rate puts, boundary-adjacent puts, standard dividend calls, long-dated high-dividend calls, and boundary-adjacent dividend calls; $K = 100$) against **Richardson-extrapolated Leisen-Reimer (`N = 2001/4001`)**.
- **Reference certification:** The extrapolation difference $|V_{\text{Rich}} - V_{4001}|$ has a median of **`0.024 bps`** (p95 `0.16 bps`, max `0.31 bps`), certifying reference accuracy to well under half a basis point across all 540 contracts.

### Overall Accuracy & Speed Results (`N = 540`)

| Method | Mean Bias (bps) | MAE (bps) | RMSE (bps) | p95 `\|Err\|` (bps) | Max `\|Err\|` (bps) | `>5 bps` (`95% CI`) | `>10 bps` (`95% CI`) | Median Latency (µs) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: |
| **BAW (1987)** | +7.16 | 11.34 | 20.81 | 49.32 | 112.53 | 51.1% `[46.8%, 55.4%]` | 30.7% `[26.9%, 34.8%]` | **72.0** |
| **Bjerksund-Stensland (2002)** | -5.27 | 5.27 | 9.35 | 14.82 | 79.71 | 34.8% `[30.8%, 39.0%]` | 12.2% `[9.6%, 15.3%]` | 309.8 |
| **CRR (`N = 100`)** | -0.26 | 1.27 | 1.99 | 4.19 | 14.17 | 2.2% `[1.2%, 3.8%]` | 0.2% `[0.0%, 1.0%]` | 889.6 |
| **Leisen-Reimer (`N = 101`)** | -1.82 | 1.85 | 2.85 | 6.36 | 13.88 | 9.1% `[6.8%, 11.8%]` | 0.6% `[0.1%, 1.6%]` | 885.7 |
| **CRR (`N = 500`)** | -0.05 | **0.23** | **0.35** | **0.74** | **1.45** | **0.0%** `[0.0%, 0.7%]` | **0.0%** `[0.0%, 0.7%]` | 5,226.4 |
| **Leisen-Reimer (`N = 501`)** | -0.35 | 0.36 | 0.55 | 1.21 | 2.40 | **0.0%** `[0.0%, 0.7%]` | **0.0%** `[0.0%, 0.7%]` | 5,187.4 |

### Per-Subregime MAE Breakdown (bps of Strike $K$)

| Sub-Regime (`n = 90` each) | BAW (1987) | BS (2002) | CRR-100 | LR-101 | CRR-500 | LR-501 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Put: Standard & Deep ITM (`T ≤ 2y`)** | 5.02 | 4.75 | 1.14 | **0.57** | 0.21 | **0.11** |
| **Put: Long-Dated High `r` (`T 2..6y`)** | 29.62 | 6.40 | **2.04** | 3.37 | **0.41** | 0.65 |
| **Put: Near Exercise Boundary** | 2.05 | 2.09 | **0.33** | 0.82 | **0.05** | 0.16 |
| **Call: Standard Dividend (`T ≤ 2y`)** | 5.27 | 5.18 | 1.27 | **0.77** | 0.26 | **0.15** |
| **Call: Long-Dated High `q` (`T 2..6y`)** | 22.21 | 7.97 | **2.17** | 4.18 | **0.37** | 0.82 |
| **Call: Near Exercise Boundary** | 3.85 | 5.21 | **0.68** | 1.36 | **0.11** | 0.27 |

### Key Findings
- **BAW (1987) vs. BS (2002) bias structure:** BAW's quadratic PDE approximation produces large two-sided errors on long-dated high-carry contracts (`+28.19 bps` mean bias on long-dated puts, max `112.53 bps`; `-3.62 bps` near call boundaries). Bjerksund-Stensland (2002) achieves `mean_bias_bps = -5.27 == -MAE` (`5.27 bps`), empirically confirming its theoretical property as a **strict lower bound** corresponding to a feasible two-step flat exercise strategy.
- **Leisen-Reimer vs. CRR regime split:** On standard maturities ($T \le 2\text{ yr}$), Leisen-Reimer's strike-aligned Peizer-Pratt lattice delivers **~2x lower MAE** than CRR at the same step count (`0.57` vs. `1.14 bps` on puts; `0.77` vs. `1.27 bps` on dividend calls; `0.11` vs. `0.21 bps` at 500 steps). However, on long-dated high-carry contracts ($T \in [2, 6]\text{ yr}$) and boundary-adjacent contracts, tilting the tree toward $K$ introduces an $O(1/N)$ per-step variance deficit ($\operatorname{Var}_{\text{LR}} / (\sigma^2 \Delta t) = 1 - O(1/N)$) that Peizer-Pratt cancels at maturity $t = T$ (preserving $O(1/N^2)$ European convergence) but not at intermediate early-exercise dates $t < T$, compounding the Bermudan discrete-monitoring negative bias (`-3.37` / `-4.18 bps` at `N = 101`) and putting `CRR-100` (`1.27 bps`, `890 µs`) and `CRR-500` (`0.23 bps`, `5,226 µs`) on the aggregate Pareto frontier. Nevertheless, Leisen-Reimer's smooth monotonic $O(1/N)$ American convergence makes it strictly superior as a Richardson-extrapolation engine (eliminating CRR's sawtooth error).

![Audit 4: American Option Approximation Accuracy vs. Richardson Leisen-Reimer Benchmark](results/figures/fig4_american_pareto.png)

---

## Practical Engineering Recommendations

1. **Always price OTM first and map ITM via exact put-call parity** using `erfc`/`erfcx` and `expm1(x)` for intrinsic value; never evaluate $S e^{-qT}\Phi(d_1) - K e^{-rT}\Phi(d_2)$ directly in low-$\sigma\sqrt{T}$ or short-expiry paths.
2. **Never deploy unbracketed Newton-Raphson for IV inversion**; use a normalized two-branch log-price Halley/Householder solver (`iv_log_halley_branch`) operating on OTM prices for zero failures, ~15.9-digit accuracy, and sub-60 µs Python latency.
3. **Avoid finite-difference bump-and-reprice for second-order Greeks** (`Gamma`, `Vanna`, `Volga`) near expiry or in wings; prefer analytical closed forms or complex-step differentiation of analytic first derivatives (and avoid naive real-part second-order complex-step formulas).
4. **Match the American pricer to latency and maturity budgets:** Use BS (2002) only for sub-millisecond screening with awareness of its `-5 bp` lower-bound bias, `LR-101` for fast $T \le 2\text{ yr}$ valuation (`< 1 bp` MAE), and `CRR-500` or Richardson-extrapolated Leisen-Reimer for long-dated or high-precision valuation (`< 0.4 bp` MAE).

---

## Reproducibility

```bash
pytest
ruff check src tests scripts
python scripts/run_audits.py
python scripts/generate_figures.py
python scripts/verify_report_parity.py
```

All headline figures and tables in this report are verified programmatically against `results/audit_summary.json` by `scripts/verify_report_parity.py`.
