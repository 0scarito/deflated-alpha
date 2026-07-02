"""Harvey-Liu multiple-testing haircuts for Sharpe ratios.

Source: Harvey, C. R. & Liu, Y. (2015), "Backtesting", Journal of Portfolio
Management 42(1), 13-28.

A strategy's per-period SR maps to a t-statistic t = SR * sqrt(T) and a
two-sided single-test p-value p_S = 2 * (1 - Phi(|t|)). Multiple testing
inflates p_S into an adjusted p_M via one of three procedures over the ordered
p-values p(1) <= ... <= p(M):

- Bonferroni:  p_i^Bonf = min(M * p_i, 1)
- Holm (FWER, step-down):  p_(i)^Holm = min(max_{j<=i} (M - j + 1) * p_(j), 1)
- BHY (FDR, step-up, Benjamini-Hochberg-Yekutieli):
      p_(M)^BHY = p_(M);  p_(i)^BHY = min(p_(i+1)^BHY, M * c(M) / i * p_(i)),
      with c(M) = sum_{j=1..M} 1/j (valid under arbitrary dependence).

The haircut Sharpe ratio inverts p_M back through the t-statistic:
t_adj = Phi^-1(1 - p_M / 2), HSR = t_adj / sqrt(T), haircut = 1 - HSR / SR.

Paper-validated: the M=6 example p = (0.005, 0.009, 0.0128, 0.0135, 0.045,
0.06) reproduces the published adjusted sequences for all three methods (see
tests). Unlike the paper's practical variant — which simulates unobserved
trials from the Harvey-Liu-Zhu factor-study distribution — this implementation
computes exact adjustments from the *observed* trial p-values, which `audit()`
always has because it receives the full trials matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

METHODS = ("bonferroni", "holm", "bhy")


def adjust_pvalues(pvalues: np.ndarray, method: str = "bonferroni") -> np.ndarray:
    """Multiple-testing-adjusted p-values, returned in the input order."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("pvalues must be a non-empty 1-D array")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    method = method.lower()

    if method == "bonferroni":
        adj_ranked = np.minimum(m * ranked, 1.0)
    elif method == "holm":
        stepdown = (m - np.arange(m)) * ranked
        adj_ranked = np.minimum(np.maximum.accumulate(stepdown), 1.0)
    elif method == "bhy":
        c_m = float(np.sum(1.0 / np.arange(1, m + 1)))
        raw = m * c_m / np.arange(1, m + 1) * ranked
        raw[-1] = ranked[-1]  # p_(M)^BHY = p_(M) seeds the step-up recursion
        adj_ranked = np.minimum.accumulate(raw[::-1])[::-1]
        adj_ranked = np.minimum(adj_ranked, 1.0)
    else:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")

    out = np.empty_like(adj_ranked)
    out[order] = adj_ranked
    return out


def sharpe_pvalue(per_period_sr: float, n_obs: int) -> float:
    """Two-sided single-test p-value of a per-period SR over ``n_obs`` periods."""
    t = abs(per_period_sr) * np.sqrt(n_obs)
    return float(2.0 * (1.0 - stats.norm.cdf(t)))


@dataclass(frozen=True)
class HaircutResult:
    method: str
    p_single: float
    p_adjusted: float
    haircut_sr: float        # per period
    haircut_pct: float       # 1 - HSR / SR
    significant: bool        # p_adjusted < alpha


def haircut_sharpe(
    observed_sr: float,
    n_obs: int,
    trial_pvalues: np.ndarray,
    candidate_index: int,
    alpha: float = 0.05,
) -> dict[str, HaircutResult]:
    """Haircut the candidate's SR under all three Harvey-Liu adjustments.

    ``trial_pvalues`` are the single-test p-values of ALL trials (candidate
    included at ``candidate_index``); the adjustment is computed jointly and
    the candidate's adjusted p-value is inverted back to a haircut SR.
    Negative or zero SRs are not haircut (the concept only applies to
    apparently attractive strategies).
    """
    p = np.asarray(trial_pvalues, dtype=float)
    p_single = float(p[candidate_index])
    results: dict[str, HaircutResult] = {}
    for method in METHODS:
        p_adj = float(adjust_pvalues(p, method)[candidate_index])
        if observed_sr <= 0:
            hsr, cut = float("nan"), float("nan")
        else:
            t_adj = stats.norm.ppf(1.0 - min(p_adj, 1.0 - 1e-16) / 2.0)
            hsr = float(max(t_adj, 0.0) / np.sqrt(n_obs))
            cut = float(1.0 - hsr / observed_sr)
        results[method] = HaircutResult(
            method=method,
            p_single=p_single,
            p_adjusted=p_adj,
            haircut_sr=hsr,
            haircut_pct=cut,
            significant=bool(p_adj < alpha),
        )
    return results
