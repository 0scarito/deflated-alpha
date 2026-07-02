"""Probabilistic Sharpe Ratio and Minimum Track Record Length.

Source: Bailey, D. H. & Lopez de Prado, M. (2012), "The Sharpe Ratio Efficient
Frontier", Journal of Risk 15(2), and as restated in "The Deflated Sharpe
Ratio" (2014), Journal of Portfolio Management 40(5).

    PSR(SR*) = Phi( (SR_hat - SR*) * sqrt(T - 1)
                    / sqrt(1 - g3*SR_hat + ((g4 - 1)/4) * SR_hat^2) )

where SR_hat is the *per-period* observed Sharpe ratio, SR* the rejection
threshold, T the number of observations, g3 the skewness and g4 the RAW
kurtosis (normal = 3) of the returns.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _psr_denominator(sr: float, skew: float, kurt: float) -> float:
    """sqrt(1 - g3*SR + ((g4-1)/4)*SR^2); NaN if the variance term is invalid."""
    inner = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr**2
    if inner <= 0:
        return float("nan")
    return float(np.sqrt(inner))


def probabilistic_sharpe_ratio(
    observed_sr: float,
    benchmark_sr: float,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """Probability that the true (per-period) SR exceeds ``benchmark_sr``.

    All Sharpe ratios are per period. ``kurt`` is raw kurtosis (normal = 3).
    """
    if n_obs < 2:
        return float("nan")
    denom = _psr_denominator(observed_sr, skew, kurt)
    if np.isnan(denom):
        return float("nan")
    z = (observed_sr - benchmark_sr) * np.sqrt(n_obs - 1.0) / denom
    return float(stats.norm.cdf(z))


def min_track_record_length(
    observed_sr: float,
    benchmark_sr: float,
    skew: float = 0.0,
    kurt: float = 3.0,
    alpha: float = 0.05,
) -> float:
    """Minimum number of observations for PSR to reach ``1 - alpha``.

    Returns NaN when ``observed_sr <= benchmark_sr`` (no finite track record
    can establish significance).
    """
    if observed_sr <= benchmark_sr:
        return float("nan")
    denom = _psr_denominator(observed_sr, skew, kurt)
    if np.isnan(denom):
        return float("nan")
    z_alpha = stats.norm.ppf(1.0 - alpha)
    return float(1.0 + (denom * z_alpha / (observed_sr - benchmark_sr)) ** 2)
