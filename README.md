# deflated-alpha

**Audit backtests for overfitting.** Feed it every strategy variation you tried — not just the winner — and it reports the probability that your best backtest is a statistical fluke: Deflated Sharpe Ratio, Probability of Backtest Overfitting (CSCV), and Harvey-Liu multiple-testing haircuts, behind one `audit()` call.

Try 100 random strategy configurations on 5 years of daily noise and the best one will show an annualized Sharpe above 1.3 — good enough to raise money. This is what the audit says about it:

```
Verdict: LIKELY_OVERFIT

| Check                       | Value  | Status |
| --------------------------- | ------ | ------ |
| Deflated Sharpe Ratio       | 0.7154 | fail   |
| PBO (CSCV)                  | 0.4206 | fail   |
| OOS degradation slope       | 0.4422 | pass   |
| P(OOS loss)                 | 0.4325 | fail   |
| Harvey-Liu adjusted p (BHY) | 0.9932 | fail   |

Harvey-Liu haircut SR (annualized): bonferroni 0.52 (62% cut), bhy 0.00 (100% cut)
Minimum track record to trust this SR at 95%: 10435 obs (~41.4 years)
```

![Distribution of 100 unskilled trial Sharpe ratios vs the selected strategy](examples/demo_chart.png)

The same audit run on a family that contains one genuinely skilled strategy returns `LIKELY_REAL` with a Deflated Sharpe of 0.998 and an 8–12% haircut — it is not a pessimism machine. Reproduce both cases with `python examples/demo_100_strategies.py`.

## Why

Every quant knows the failure mode: try N variations, keep the best, report its Sharpe. The statistics to correct for this have existed for a decade — López de Prado's Deflated Sharpe Ratio and CSCV, Harvey & Liu's haircuts — but the best-known open implementation ([mlfinlab](https://github.com/hudson-and-thames/mlfinlab)) moved behind a paywall. `deflated-alpha` is a small, tested, MIT-licensed implementation of exactly that evaluation stack.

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

report = audit(trials, periods_per_year=252)
print(report.to_markdown())

report.verdict          # "LIKELY_REAL" | "INCONCLUSIVE" | "LIKELY_OVERFIT"
report.dsr.dsr          # P(true SR > 0, given you picked the best of N trials)
report.pbo.pbo          # P(IS winner underperforms the OOS median)
report.haircuts["bhy"]  # Harvey-Liu haircut Sharpe under FDR control
```

From a vectorbt parameter sweep: `audit(from_vectorbt(portfolio))`.

## What each number means

- **Deflated Sharpe Ratio** (Bailey & López de Prado 2014). The Probabilistic Sharpe Ratio evaluated against the expected maximum Sharpe of N unskilled trials (False Strategy theorem), correcting jointly for selection bias, short samples, skewness and fat tails. DSR ≥ 0.95 is the usual bar.
- **PBO via CSCV** (Bailey, Borwein, López de Prado & Zhu 2017). Splits the sample into S blocks, forms all C(S, S/2) symmetric IS/OOS partitions, and measures how often the in-sample winner falls at or below the out-of-sample median. Pure noise gives ≈ 0.5; the paper suggests rejecting above 0.05.
- **Harvey-Liu haircuts** (Harvey & Liu 2015). Converts the winner's Sharpe to a t-statistic, adjusts its p-value for the number of trials under Bonferroni, Holm (FWER) and BHY (FDR), and inverts back to a "haircut" Sharpe. Unlike the paper's simulation-based variant, adjustments here are computed exactly from the observed trials' p-values.
- **Minimum track record length** (Bailey & López de Prado 2012). How many observations you would need before this Sharpe clears the deflated threshold at 95% confidence.
- **Effective trials** (DSR paper, Appendix 3). Correlated sweeps overstate N: the audit deflates against the implied independent count N̂ = ρ̄ + (1−ρ̄)·M from the trials' average correlation, and reports both counts. Disable with `audit(..., use_effective_trials=False)`.

Verdict thresholds are documented in `deflated_alpha.audit.Thresholds` and configurable.

## Validation

The test suite reproduces the papers' published examples exactly:

- DSR numerical example (JPM 2014): N=100, V[SR]=1/500, T=1250, skew −3, kurtosis 10, annualized SR 2.5 → **DSR = 0.9004**; N=46 → **0.9505**; normal returns at N=88 → **0.9505**.
- Harvey-Liu M=6 example (JPM 2015): ordered p-values (0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06) → Bonferroni (0.03, 0.054, 0.0768, 0.081, 0.27, 0.36), Holm (0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09), BHY (0.0496, 0.0496, 0.0496, 0.0496, 0.06, 0.06) with c(6) = 2.45.
- CSCV structure (JoCF 2017): S=16 → 12,870 combinations; pure noise → E[PBO] ≈ 0.5; an injected genuine edge → PBO < 0.05.
- Effective trials (DSR Appendix 3): identical trials collapse to N̂ = 1, independent trials keep N̂ ≈ M, and a constructed ρ = 0.36 factor structure reproduces eq. 9 exactly.

Run `pytest` to check.

## Limitations

- **Effective N is a linear-correlation estimate.** The Appendix 3 correction only sees linear dependence, and when M is not much smaller than T the correlation matrix is ill-conditioned — ρ̄ itself can be overfit (the paper says as much). It also can't see trials you ran but didn't pass in: the audit only knows about the columns it receives.
- **Per-dataset PBO is noisy.** CSCV combinations share blocks; a single dataset's PBO can sit far from its expectation. Read it together with the other checks, not alone.
- **The degradation slope is mechanical when one strategy dominates.** IS/OOS halves are complements, so a constant winner shows anti-correlated halves even with real skill. The report annotates this case.
- Statistics, not investment advice. A passing audit means "not obviously a fluke", nothing more.

## References

- Bailey & López de Prado (2012), *The Sharpe Ratio Efficient Frontier*, Journal of Risk 15(2).
- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*, Journal of Portfolio Management 40(5).
- Bailey, Borwein, López de Prado & Zhu (2017), *The Probability of Backtest Overfitting*, Journal of Computational Finance 20(4).
- Harvey & Liu (2015), *Backtesting*, Journal of Portfolio Management 42(1).

MIT © Oscar Caudreliez
