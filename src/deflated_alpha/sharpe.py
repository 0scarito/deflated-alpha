"""Sharpe ratio and return-moment helpers.

Conventions used throughout this package:

- The Sharpe ratio is *per period* (not annualized) unless stated otherwise.
  Every formula from the source papers operates on per-period SR; annualization
  is presentation only.
- ``kurtosis`` is RAW kurtosis (a normal distribution has kurtosis 3), matching
  the notation of Bailey & Lopez de Prado (2012, 2014).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def sharpe_ratio(returns: np.ndarray, risk_free: float = 0.0) -> float:
    """Per-period Sharpe ratio: mean excess return over sample std (ddof=1)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return float("nan")
    excess = r - risk_free
    sd = excess.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(excess.mean() / sd)


def annualized_sharpe(returns: np.ndarray, periods_per_year: int = 252,
                      risk_free: float = 0.0) -> float:
    """Annualized Sharpe ratio, ``sqrt(periods_per_year)`` scaling."""
    return sharpe_ratio(returns, risk_free) * np.sqrt(periods_per_year)


def return_moments(returns: np.ndarray) -> tuple[float, float]:
    """(skewness, raw kurtosis) of a return series.

    Raw kurtosis: normal returns give 3.0 (``fisher=False``), as required by the
    PSR/DSR formulas.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    return skew, kurt
