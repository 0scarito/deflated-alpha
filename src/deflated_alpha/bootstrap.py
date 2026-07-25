"""Bootstrap data-snooping tests: White's Reality Check and Hansen's SPA.

These are the *resampling* counterpart to the analytical Deflated Sharpe Ratio.
Instead of deriving the expected maximum statistic of N unskilled trials in
closed form (the False Strategy theorem behind :mod:`deflated_alpha.dsr`), the
data-snooping tests build the null distribution of the *best* strategy's
performance by resampling the observed returns — and answer the same question:
is the winner's edge distinguishable from the best of many lucky draws?

Sources
-------
Politis, D. N. & Romano, J. P. (1994), "The Stationary Bootstrap", Journal of
the American Statistical Association 89(428), 1303-1313. Blocks of random
(geometric) length preserve the serial dependence of a stationary series while
keeping the resample itself stationary; mean block length is ``1 / q``.

White, H. (2000), "A Reality Check for Data Snooping", Econometrica 68(5),
1097-1126. For N strategies with per-period performance ``f_k``, the observed
statistic is ``V = max_k sqrt(T) * f_bar_k``. The bootstrap null recentres each
strategy on its own sample mean — ``V*_b = max_k sqrt(T) * (f_bar*_bk -
f_bar_k)`` — which is the crux: without recentring, the maximum of N sample
means is compared against a distribution that already contains the same
selection bias, and every winner looks significant.

Hansen, P. R. (2005), "A Test for Superior Predictive Ability", Journal of
Business & Economic Statistics 23(4), 365-380. Studentises each performance by
its bootstrap standard deviation ``omega_k`` and floors contributions at zero
(``T_SPA = max_k max(sqrt(T) * f_bar_k / omega_k, 0)``), then removes the
Reality Check's sensitivity to poor, irrelevant strategies by *not* recentring
the ones whose sample mean is significantly negative. Three recentrings give a
lower (liberal), consistent (recommended) and upper (conservative) p-value with
``p_lower <= p_consistent <= p_upper``.

Note on the recentring assignment: the sample-mean threshold that decides which
strategies keep their recentring is what orders the three p-values. Recentring a
poor strategy on its own (negative) mean lets its zero-mean bootstrap
fluctuations enter the maximum and *inflates* the p-value; dropping it (recentre
on 0, so it stays far negative and never enters the max) *deflates* the p-value.
Hence the liberal ``lower`` variant recentres the fewest strategies (only the
non-negative ones) and the conservative ``upper`` variant recentres all of them,
which is what yields Hansen's ``p_lower <= p_consistent <= p_upper`` ordering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def stationary_bootstrap_indices(
    n_obs: int, q: float, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """Row indices for ``n_boot`` stationary-bootstrap resamples of length ``n_obs``.

    Politis & Romano (1994). Each path starts at a uniform-random index; at
    every subsequent step it restarts at a fresh uniform-random index with
    probability ``q``, otherwise it advances to ``(previous + 1) mod n_obs``.
    Block lengths are therefore geometric with mean ``1 / q``, and wrapping at
    ``n_obs`` keeps every position equally likely (circular bootstrap).

    Parameters
    ----------
    n_obs : length T of the observed series (and of every resample).
    q : restart probability in (0, 1]; mean block length is ``1 / q``.
    n_boot : number of resamples B.
    rng : a seeded ``numpy.random.Generator`` (the caller owns the seed).

    Returns
    -------
    ndarray of shape ``(n_boot, n_obs)`` with integer indices in ``[0, n_obs)``.
    """
    if n_obs < 1:
        raise ValueError("n_obs must be >= 1")
    if not 0.0 < q <= 1.0:
        raise ValueError("q (restart probability) must lie in (0, 1]")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")

    idx = np.empty((n_boot, n_obs), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n_obs, size=n_boot)
    for t in range(1, n_obs):
        restart = rng.random(n_boot) < q
        advance = (idx[:, t - 1] + 1) % n_obs
        fresh = rng.integers(0, n_obs, size=n_boot)
        idx[:, t] = np.where(restart, fresh, advance)
    return idx


def _performance_matrix(returns: np.ndarray, benchmark: float | np.ndarray) -> np.ndarray:
    """T x N matrix of performance ``returns - benchmark`` (scalar or length-T)."""
    d = np.asarray(returns, dtype=float)
    if d.ndim != 2 or d.shape[1] < 1:
        raise ValueError("returns must be a T x N matrix with N >= 1 strategy")
    b = np.asarray(benchmark, dtype=float)
    if b.ndim == 0:
        return d - b
    if b.ndim == 1 and b.shape[0] == d.shape[0]:
        return d - b[:, None]
    raise ValueError("benchmark must be a scalar or a length-T array")


def _resampled_means(d: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Bootstrap resample means: ``out[b, k] = mean_t d[idx[b, t], k]`` (B x N)."""
    n_boot = idx.shape[0]
    out = np.empty((n_boot, d.shape[1]), dtype=float)
    for b in range(n_boot):
        out[b] = d[idx[b]].mean(axis=0)
    return out


@dataclass(frozen=True)
class RCResult:
    statistic: float        # V = max_k sqrt(T) * f_bar_k
    p_value: float          # P(V* > V) over the recentred bootstrap
    best_strategy: int      # argmax_k f_bar_k
    n_strategies: int
    n_boot: int

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"RCResult(p_value={self.p_value:.4f}, statistic={self.statistic:.3f}, "
            f"best_strategy={self.best_strategy}, n_strategies={self.n_strategies})"
        )


def reality_check(
    returns: np.ndarray,
    benchmark: float | np.ndarray = 0.0,
    q: float = 0.1,
    n_boot: int = 1000,
    seed: int = 0,
) -> RCResult:
    """White's (2000) Reality Check for Data Snooping.

    Parameters
    ----------
    returns : T x N per-period returns, one column per strategy tried.
    benchmark : scalar or length-T series subtracted from every strategy;
        ``f_bar_k`` is the mean of ``returns[:, k] - benchmark``.
    q : stationary-bootstrap restart probability (mean block length ``1 / q``).
    n_boot : number of bootstrap resamples.
    seed : seed for the internal ``numpy.random.Generator``.

    Returns
    -------
    RCResult with the observed statistic ``V``, the recentred-bootstrap
    p-value, the index of the best strategy and the resample counts.
    """
    d = _performance_matrix(returns, benchmark)
    t_obs, n_strat = d.shape
    sqrt_t = np.sqrt(t_obs)
    f_bar = d.mean(axis=0)
    v = float(np.max(sqrt_t * f_bar))
    best = int(np.argmax(f_bar))

    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(t_obs, q, n_boot, rng)
    f_bar_star = _resampled_means(d, idx)
    v_star = np.max(sqrt_t * (f_bar_star - f_bar), axis=1)  # recentring is the crux
    p = float(np.mean(v_star > v))
    return RCResult(
        statistic=v,
        p_value=p,
        best_strategy=best,
        n_strategies=n_strat,
        n_boot=n_boot,
    )


@dataclass(frozen=True)
class SPAResult:
    statistic: float            # T_SPA = max_k max(sqrt(T) * f_bar_k / omega_k, 0)
    p_value_lower: float        # liberal bound (recentre only non-negative means)
    p_value_consistent: float   # recommended (drop only significantly-negative means)
    p_value_upper: float        # conservative bound (recentre every strategy)
    best_strategy: int          # argmax_k of the studentised performance
    n_strategies: int
    n_boot: int

    @property
    def p_value(self) -> float:
        """The consistent p-value — the one Hansen (2005) recommends reporting."""
        return self.p_value_consistent

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"SPAResult(p_consistent={self.p_value_consistent:.4f}, "
            f"p_lower={self.p_value_lower:.4f}, p_upper={self.p_value_upper:.4f}, "
            f"statistic={self.statistic:.3f}, best_strategy={self.best_strategy})"
        )


def spa_test(
    returns: np.ndarray,
    benchmark: float | np.ndarray = 0.0,
    q: float = 0.1,
    n_boot: int = 1000,
    seed: int = 0,
) -> SPAResult:
    """Hansen's (2005) Test for Superior Predictive Ability.

    Studentises each strategy's performance by its bootstrap standard deviation
    ``omega_k`` and floors contributions at zero, then reports three p-values
    that differ only in how they recentre poorly-performing strategies:

    - ``lower`` (liberal): recentre only strategies with ``f_bar_k >= 0``.
    - ``consistent`` (recommended): recentre unless the studentised mean is
      below ``-sqrt(2 * log(log(T)))`` — i.e. drop only strategies that are
      *significantly* worse than the benchmark.
    - ``upper`` (conservative): recentre every strategy (the Reality Check rule).

    The three obey ``p_lower <= p_consistent <= p_upper``. Zero-variance columns
    (``omega_k = 0``) are dropped from every maximum. Parameters match
    :func:`reality_check`.
    """
    d = _performance_matrix(returns, benchmark)
    t_obs, n_strat = d.shape
    sqrt_t = np.sqrt(t_obs)
    f_bar = d.mean(axis=0)

    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(t_obs, q, n_boot, rng)
    f_bar_star = _resampled_means(d, idx)
    centered = f_bar_star - f_bar  # B x N, mean-zero bootstrap fluctuations

    # omega_k: bootstrap std of sqrt(T) * f_bar_k, taken about f_bar (Hansen eq. 9).
    omega = np.sqrt(np.mean((sqrt_t * centered) ** 2, axis=0))
    omega = np.where(omega < 1e-12, np.nan, omega)  # guard zero-variance columns

    t_stat = sqrt_t * f_bar / omega
    floored = np.where(np.isnan(t_stat), -np.inf, np.maximum(t_stat, 0.0))
    t_spa = float(np.max(floored))
    best = int(np.argmax(np.where(np.isnan(t_stat), -np.inf, t_stat)))

    a_t = np.sqrt(2.0 * np.log(np.log(max(t_obs, 3))))
    keep = {
        "lower": f_bar >= 0.0,
        "consistent": t_stat >= -a_t,  # NaN t_stat compares False -> dropped
        "upper": np.ones(n_strat, dtype=bool),
    }

    def _p(mask: np.ndarray) -> float:
        g = np.where(mask, f_bar, 0.0)
        z = sqrt_t * (f_bar_star - g) / omega
        z = np.where(np.isnan(z), -np.inf, z)
        z_star = np.max(np.maximum(z, 0.0), axis=1)
        return float(np.mean(z_star > t_spa))

    return SPAResult(
        statistic=t_spa,
        p_value_lower=_p(keep["lower"]),
        p_value_consistent=_p(keep["consistent"]),
        p_value_upper=_p(keep["upper"]),
        best_strategy=best,
        n_strategies=n_strat,
        n_boot=n_boot,
    )
