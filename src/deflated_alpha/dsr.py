"""Deflated Sharpe Ratio and the False Strategy theorem.

Source: Bailey, D. H. & Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio:
Correcting for Selection Bias, Backtest Overfitting and Non-Normality",
Journal of Portfolio Management 40(5), 94-107.

The expected maximum Sharpe ratio across N independent trials whose SR
estimates have variance V (False Strategy theorem, eq. 1/2):

    SR* = E[{SR_n}] + sqrt(V[{SR_n}]) * ( (1 - gamma) * Z^-1(1 - 1/N)
                                          + gamma * Z^-1(1 - 1/(N*e)) )

with gamma the Euler-Mascheroni constant. DSR is then the PSR evaluated at
this selection-bias-aware threshold: DSR = PSR(SR*).

Paper-validated: the numerical example (N=100, V=1/500, T=1250, skew=-3,
kurt=10, annualized SR 2.5 on daily data) yields DSR = 0.9004, and 0.9505 for
N=46 — both reproduced by the test suite.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .psr import probabilistic_sharpe_ratio

EULER_MASCHERONI = 0.5772156649015329


def expected_max_sharpe(
    trials_sr_variance: float,
    n_trials: float,
    trials_sr_mean: float = 0.0,
) -> float:
    """Expected maximum per-period SR among ``n_trials`` unskilled trials.

    ``trials_sr_variance`` is the cross-sectional variance of the trials' SR
    estimates. Under the DSR null hypothesis the mean is 0 (no skill), which is
    the default. ``n_trials`` may be fractional (the implied independent count
    from ``effective_trials``); at ``n_trials <= 1`` there is no selection
    effect, so the threshold collapses to the trials' mean.
    """
    if trials_sr_variance < 0 or n_trials < 1:
        return float("nan")
    if n_trials <= 1.0:
        return float(trials_sr_mean)
    g = EULER_MASCHERONI
    max_z = (1.0 - g) * stats.norm.ppf(1.0 - 1.0 / n_trials) + g * stats.norm.ppf(
        1.0 - 1.0 / (n_trials * np.e)
    )
    return float(trials_sr_mean + np.sqrt(trials_sr_variance) * max_z)


@dataclass(frozen=True)
class DSRResult:
    dsr: float
    expected_max_sr: float  # per period
    n_trials: float         # may be fractional when using effective trials
    trials_sr_variance: float


def deflated_sharpe_ratio(
    observed_sr: float,
    n_obs: int,
    n_trials: float,
    trials_sr_variance: float,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> DSRResult:
    """Deflated Sharpe Ratio of the best of ``n_trials`` backtests.

    Parameters
    ----------
    observed_sr : per-period SR of the selected (best) strategy.
    n_obs : length T of the return series.
    n_trials : number of effectively independent trials N.
    trials_sr_variance : variance of the SR estimates across trials.
    skew, kurt : moments of the selected strategy's returns (kurt raw).
    """
    sr_star = expected_max_sharpe(trials_sr_variance, n_trials)
    dsr = probabilistic_sharpe_ratio(observed_sr, sr_star, n_obs, skew, kurt)
    return DSRResult(
        dsr=dsr,
        expected_max_sr=sr_star,
        n_trials=n_trials,
        trials_sr_variance=trials_sr_variance,
    )


def dsr_from_trials(
    trial_srs: np.ndarray,
    observed_sr: float,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
    n_trials: float | None = None,
) -> DSRResult:
    """DSR where V[{SR_n}] (and N, unless overridden) come from the trial SRs.

    Pass ``n_trials`` to use an implied independent count (see
    ``effective_trials``) instead of the raw vector length.
    """
    srs = np.asarray(trial_srs, dtype=float)
    srs = srs[~np.isnan(srs)]
    if srs.size < 2:
        return DSRResult(float("nan"), float("nan"), float(srs.size), float("nan"))
    return deflated_sharpe_ratio(
        observed_sr=observed_sr,
        n_obs=n_obs,
        n_trials=float(srs.size) if n_trials is None else float(n_trials),
        trials_sr_variance=float(srs.var(ddof=1)),
        skew=skew,
        kurt=kurt,
    )
