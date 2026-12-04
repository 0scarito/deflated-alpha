# deflated-alpha

**Audit backtests for overfitting.** Feed it every strategy variation you tried — not just the winner — and it reports the probability that your best backtest is a statistical fluke, running the whole published toolkit behind one `audit()` call.

The backtest-overfitting literature has grown four complementary families of test. `deflated-alpha` implements all four and runs them together:

| School | Question it answers | This package |
| --- | --- | --- |
| **Analytical** | Is the winner's Sharpe beyond the expected max of N unskilled trials? | Deflated Sharpe Ratio, PSR, MinTRL (Bailey & López de Prado 2012/2014) |
| **Combinatorial** | Does the in-sample winner keep winning out of sample? | PBO via CSCV (Bailey, Borwein, López de Prado & Zhu 2017) |
| **Multiple-testing** | How much of the Sharpe survives a p-value haircut for N trials? | Harvey-Liu Bonferroni / Holm / BHY (Harvey & Liu 2015) |
| **Bootstrap data-snooping** | Is the best strategy significant against a resampled null? | White's Reality Check, Hansen's SPA (White 2000, Hansen 2005) |

The first is closed-form, the last is its resampling counterpart; the middle two attack the same selection bias from different angles. No single test is sufficient — the worked examples below show a case where the analytical and bootstrap tests are fooled, while the combinatorial and multiple-testing ones catch the overfit.

Try 100 random strategy configurations on 5 years of daily noise and the best one shows an annualized Sharpe of 1.36 — good enough to raise money. This is what the audit says about it:

```
Verdict: LIKELY_OVERFIT

| Check                       | Value  | Status |
| --------------------------- | ------ | ------ |
| Deflated Sharpe Ratio       | 0.7154 | fail   |
| PBO (CSCV)                  | 0.4206 | fail   |
| OOS degradation slope       | 0.4422 | pass   |
| P(OOS loss)                 | 0.4325 | fail   |
| Harvey-Liu adjusted p (BHY) | 0.9932 | fail   |

Harvey-Liu haircut SR (annualized): bonferroni 0.52 (62% cut), holm 0.52 (62% cut), bhy 0.00 (100% cut)
Minimum track record to trust this SR at 95%: 10430 obs (~41.4 years)
```

![Distribution of 100 unskilled trial Sharpe ratios vs the selected strategy](examples/gallery_noise.png)

The same audit run on a family that contains one genuinely skilled strategy returns `LIKELY_REAL` with a Deflated Sharpe of 0.999. That edge is large (annualized Sharpe 1.94 over 10 years); smaller ones are usually rejected, see [Limitations](#limitations). Reproduce the report above with `deflated-alpha demo` and both cases with `python examples/gallery.py`.

## Why

Every quant knows the failure mode: try N variations, keep the best, report its Sharpe. The statistics to correct for this have existed for decades — López de Prado's Deflated Sharpe Ratio and CSCV, Harvey & Liu's haircuts, White's Reality Check and Hansen's SPA — but the best-known open implementation ([mlfinlab](https://github.com/hudson-and-thames/mlfinlab)) moved behind a paywall, and the bootstrap tests usually live in scattered econometrics packages. `deflated-alpha` is a small, tested, MIT-licensed implementation of the whole evaluation stack.

## Install

```sh
pip install git+https://github.com/0scarito/deflated-alpha.git
# or, with charts:
pip install "deflated-alpha[plot] @ git+https://github.com/0scarito/deflated-alpha.git"
```

Requires Python ≥ 3.10. Dependencies: numpy, scipy, pandas (matplotlib optional).

## Quickstart

```python
import pandas as pd
from deflated_alpha import audit

# trials: T x N per-period returns, one column per configuration you tried.
# Passing ALL trials is the whole point — the winner alone cannot be audited.
trials = pd.read_parquet("my_parameter_sweep_returns.parquet")

report = audit(trials, periods_per_year=252, bootstrap=True)
print(report.to_markdown())

report.verdict                    # "LIKELY_REAL" | "INCONCLUSIVE" | "LIKELY_OVERFIT"
report.dsr.dsr                    # P(true SR > expected best of N unskilled trials)
report.pbo.pbo                    # P(IS winner underperforms the OOS median)
report.haircuts["bhy"]            # Harvey-Liu haircut Sharpe under FDR control
report.spa.p_value_consistent     # Hansen SPA data-snooping p-value (bootstrap=True)
report.reality_check.p_value      # White Reality Check p-value (bootstrap=True)
```

From a vectorbt parameter sweep: `audit(from_vectorbt(portfolio))`.

## Command line

Installing the package puts a `deflated-alpha` console script on your path. Point it at a wide T × N CSV (header = strategy names, one row per period):

```sh
deflated-alpha audit my_sweep.csv --periods-per-year 252 --bootstrap
deflated-alpha demo          # the noise example above, no data needed
```

`--bootstrap` adds White's Reality Check and Hansen's SPA to the report; `--n-blocks` sets the CSCV block count S (default 16), `--n-boot` the bootstrap resample count. A missing, empty, or single-column CSV exits non-zero with a clear message.

## What each number means

- **Deflated Sharpe Ratio** (Bailey & López de Prado 2014). The Probabilistic Sharpe Ratio evaluated against the expected maximum Sharpe of N unskilled trials (False Strategy theorem), correcting jointly for selection bias, short samples, skewness and fat tails. DSR ≥ 0.95 is the usual bar.
- **PBO via CSCV** (Bailey, Borwein, López de Prado & Zhu 2017). Splits the sample into S blocks, forms all C(S, S/2) symmetric IS/OOS partitions, and measures how often the in-sample winner falls at or below the out-of-sample median. Pure noise gives ≈ 0.5; the paper suggests rejecting above 0.05.
- **Harvey-Liu haircuts** (Harvey & Liu 2015). Converts the winner's Sharpe to a t-statistic, adjusts its p-value for the number of trials under Bonferroni, Holm (FWER) and BHY (FDR), and inverts back to a "haircut" Sharpe. Adjustments here are computed exactly from the observed trials' p-values.
- **Bootstrap data-snooping** (White 2000, Hansen 2005). The resampling counterpart to the DSR: instead of a closed-form expected maximum, it builds the null distribution of the *best* strategy's performance with the stationary bootstrap (Politis & Romano 1994) and recentres each strategy on its own mean — the crux that stops every winner from looking significant. White's Reality Check gives one p-value; Hansen's SPA studentises the performances and reports lower / consistent / upper p-values, with the **consistent** one recommended. A small p-value means the edge survives the resampled null.
- **Minimum track record length** (Bailey & López de Prado 2012). How many observations you would need before this Sharpe clears the deflated threshold at 95% confidence.
- **Effective trials** (DSR paper, Appendix 3). Correlated sweeps overstate N: the audit deflates against the implied independent count N̂ = ρ̄ + (1−ρ̄)·M from the trials' average correlation, and reports both counts. Disable with `audit(..., use_effective_trials=False)`.

Verdict thresholds are documented in `deflated_alpha.audit.Thresholds` and configurable.

## Examples gallery

`python examples/gallery.py` runs three backtests through one audit and writes a committed chart for each. The verdicts and numbers below are the actual output of that script:

| Case | Setup | Best annualized SR | Verdict | DSR | PBO | SPA (consistent) |
| --- | --- | --- | --- | --- | --- | --- |
| **(a) pure noise** | best of 100 zero-skill configs, 1250 days | 1.36 | `LIKELY_OVERFIT` | 0.715 | 0.421 | 0.154 |
| **(b) SMA crossover** | grid of 48 crossovers on one driftless random walk, 1000 days | 1.31 | `LIKELY_OVERFIT` | 0.989 | 0.782 | 0.019 |
| **(c) genuine edge** | 19 noise strategies + 1 real edge, 2520 days | 1.94 | `LIKELY_REAL` | 0.999 | 0.000 | 0.000 |

Case **(b)** is the classic overfit and the reason to run every school. The best moving-average crossover on a *zero-drift* random walk shows a 1.31 Sharpe; its Deflated Sharpe (0.989) clears the 0.95 bar and the bootstrap SPA calls it significant (p = 0.019). The benchmark explains the bootstrap result: the walk has no drift by construction, but this path happened to rise 61%, and a long-only crossover collects part of that rise. Tested against buy-and-hold instead of zero, the SPA p-value is 0.402. `audit()` always tests against zero; pass `benchmark=` to `spa_test` directly for long-only strategies. PBO/CSCV — which directly tests whether the in-sample winner persists out of sample — reads 0.782, the Harvey-Liu adjusted p-value (BHY) is 0.163, and the aggregate verdict is `LIKELY_OVERFIT`. The path was picked as an illustration: over 100 random walks, the Deflated Sharpe passed on 2. Reproduce with `python examples/error_rates.py`.

![Best SMA crossover on a driftless random walk](examples/gallery_sma_crossover.png)

## Validation

The test suite reproduces the papers' published examples exactly and checks the bootstrap tests' statistical behaviour by simulation:

- DSR numerical example (JPM 2014): N=100, V[SR]=1/500, T=1250, skew −3, kurtosis 10, annualized SR 2.5 → **DSR = 0.9004**; N=46 → **0.9505**; normal returns at N=88 → **0.9505**.
- Harvey-Liu M=6 example (JPM 2015): ordered p-values (0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06) → Bonferroni (0.03, 0.054, 0.0768, 0.081, 0.27, 0.36), Holm (0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09), BHY (0.0496, 0.0496, 0.0496, 0.0496, 0.06, 0.06) with c(6) = 2.45.
- CSCV structure (JoCF 2017): S=16 → 12,870 combinations; pure noise → E[PBO] ≈ 0.5; an injected genuine edge → PBO < 0.05.
- Effective trials (DSR Appendix 3): identical trials collapse to N̂ = 1, independent trials keep N̂ ≈ M, and a constructed ρ = 0.36 factor structure reproduces eq. 9 exactly.
- Stationary bootstrap (JASA 1994): empirical mean block length matches 1/q for q ∈ {0.05, 0.1, 0.2}.
- **Size** under the global null (50 seeds of iid T=750, N=8): the recentring keeps the tests correctly sized — mean p-value ≈ **0.54** (Reality Check) and **0.53** (SPA consistent), with a 5%-rejection rate of **2–4%**. A naive max-t with no recentring would sit near zero; that these do not is the whole point of White/Hansen recentring.
- **Power** (T=1000, N=15, one injected edge): both the Reality Check and the SPA consistent p-value are ≈ **0.003** and correctly identify the injected strategy as the best.

Run `pytest` to check.

## Limitations

- **The audit has low power, so a rejection is weak evidence that an edge is fake.** In 100 simulated sets of 20 strategies over 5 years with one real edge, a true annualized Sharpe of 1 came back `LIKELY_REAL` 4 times and `LIKELY_OVERFIT` 89 times; a true Sharpe of 2 came back `LIKELY_REAL` 60 times and `LIKELY_OVERFIT` 21 times. In 100 sets of pure noise it never returned `LIKELY_REAL`. Read `LIKELY_OVERFIT` as "this data does not rule out luck". Reproduce with `python examples/error_rates.py`.
- **Effective N is a linear-correlation estimate.** The Appendix 3 correction only sees linear dependence, and when M is not much smaller than T the correlation matrix is ill-conditioned — ρ̄ itself can be overfit (the paper says as much). It also can't see trials you ran but didn't pass in: the audit only knows about the columns it receives.
- **Per-dataset PBO is noisy.** CSCV combinations share blocks; a single dataset's PBO can sit far from its expectation. Read it together with the other checks, not alone.
- **The degradation slope is mechanical when one strategy dominates.** IS/OOS halves are complements, so a constant winner shows anti-correlated halves even with real skill. The report annotates this case.
- **The bootstrap tests depend on the block length.** The stationary bootstrap resamples in blocks of geometric length with mean 1/q; the default q = 0.1 (mean block 10) suits daily data with modest autocorrelation. Too short and serial dependence leaks away, too long and the resamples lose variety. Report and tune q for your frequency.
- **The bootstrap tests cost O(n_boot · T · N).** They are off by default (`bootstrap=False`); at n_boot = 1000 over a large sweep they add real time.
- **Report the SPA consistent p-value.** The lower and upper variants are liberal and conservative bounds (p_lower ≤ p_consistent ≤ p_upper); the consistent one is the only asymptotically correct choice, because it recentres a poor strategy only when it is not *significantly* worse than the benchmark.
- Statistics, not investment advice. A passing audit means "not obviously a fluke", nothing more.

## References

- Politis & Romano (1994), *The Stationary Bootstrap*, Journal of the American Statistical Association 89(428).
- White (2000), *A Reality Check for Data Snooping*, Econometrica 68(5).
- Bailey & López de Prado (2012), *The Sharpe Ratio Efficient Frontier*, Journal of Risk 15(2).
- Hansen (2005), *A Test for Superior Predictive Ability*, Journal of Business & Economic Statistics 23(4).
- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*, Journal of Portfolio Management 40(5).
- Bailey, Borwein, López de Prado & Zhu (2017), *The Probability of Backtest Overfitting*, Journal of Computational Finance 20(4).
- Harvey & Liu (2015), *Backtesting*, Journal of Portfolio Management 42(1).

MIT © Oscar Caudreliez
