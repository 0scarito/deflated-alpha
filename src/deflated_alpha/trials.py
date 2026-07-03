"""Implied number of independent trials for correlated backtests.

Source: Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio", Appendix 3.

DSR's False Strategy threshold assumes N *independent* trials. Real parameter
sweeps are correlated, so using the raw trial count M overstates the selection
bias. Appendix 3 derives an implied independent count from the equal-weighted
average off-diagonal correlation rho-bar of the trials' returns (eq. 8):

    rho_bar = (sum of all correlation entries - M) / (M * (M - 1))

and interpolates between the two extremes (rho=0 -> N=M, rho=1 -> N=1), eq. 9:

    N_hat = rho_bar + (1 - rho_bar) * M

Caveats stated by the paper (kept here on purpose): correlation is a limited,
linear notion of dependence; and when M is not much smaller than T the
correlation matrix is ill-conditioned and rho-bar itself may be overfit.
Negative average correlation (possible for small M) is clipped to 0, i.e.
trials are treated as independent at most.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EffectiveTrials:
    n_effective: float      # N_hat, in [1, M]
    n_observed: int         # M
    avg_correlation: float  # rho_bar, clipped to [0, 1]


def effective_trials(returns: np.ndarray) -> EffectiveTrials:
    """Implied independent trial count N_hat from a T x M returns matrix."""
    m_mat = np.asarray(returns, dtype=float)
    if m_mat.ndim != 2 or m_mat.shape[1] < 1:
        raise ValueError("returns must be a T x M matrix")
    m = m_mat.shape[1]
    if m == 1:
        return EffectiveTrials(1.0, 1, 1.0)

    corr = np.corrcoef(m_mat, rowvar=False)
    # columns with zero variance produce NaNs; treat them as uncorrelated
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)

    rho_bar = (corr.sum() - m) / (m * (m - 1))
    rho_bar = float(np.clip(rho_bar, 0.0, 1.0))
    n_hat = rho_bar + (1.0 - rho_bar) * m
    return EffectiveTrials(float(np.clip(n_hat, 1.0, m)), m, rho_bar)
