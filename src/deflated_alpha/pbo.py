"""Probability of Backtest Overfitting via CSCV.

Source: Bailey, Borwein, Lopez de Prado & Zhu (2017), "The Probability of
Backtest Overfitting", Journal of Computational Finance 20(4). Algorithm 2.3
(combinatorially symmetric cross-validation):

1. Collect the T x N matrix M of per-period returns, one column per trial.
2. Partition the rows, in order, into S disjoint blocks (S even).
3. For each of the C(S, S/2) combinations c: the S/2 chosen blocks form the
   in-sample (IS) set J, the complement the out-of-sample (OOS) set J-bar.
4. Rank strategies IS and OOS (rank N = best). Let n* be the IS winner and
   omega-bar = OOS_rank(n*) / (N + 1) its relative OOS rank.
5. logit lambda = ln(omega-bar / (1 - omega-bar)). PBO = P(lambda <= 0): the
   frequency with which the IS winner performs at or below the OOS median.

The paper's example uses S=16 (12,870 combinations). Ties in the IS argmax are
resolved to the lowest column index; a tie at exactly the OOS median counts
toward PBO (lambda = 0 is included), a conservative choice.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np


@dataclass(frozen=True)
class PBOResult:
    pbo: float
    logits: np.ndarray            # one per combination
    is_stats: np.ndarray          # IS performance of the IS winner, per combination
    oos_stats: np.ndarray         # OOS performance of that same strategy
    degradation_slope: float      # OLS slope of OOS on IS winner performance
    degradation_intercept: float
    p_oos_loss: float             # P(OOS perf of IS winner < 0)
    n_combinations: int
    n_blocks: int

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"PBOResult(pbo={self.pbo:.4f}, combos={self.n_combinations}, "
            f"slope={self.degradation_slope:.3f}, p_oos_loss={self.p_oos_loss:.3f})"
        )


def _combo_sharpes(block_sums, block_sumsq, mask, rows_per_side):
    """Per-period Sharpe for every (combination, strategy) pair.

    ``mask`` is (C x S) boolean; block_sums/block_sumsq are (S x N).
    Sharpe uses the sample std (ddof=1), consistent with sharpe.sharpe_ratio.
    """
    sums = mask @ block_sums            # C x N
    sumsq = mask @ block_sumsq          # C x N
    t = float(rows_per_side)
    mean = sums / t
    var = (sumsq - t * mean**2) / (t - 1.0)
    var = np.where(var <= 0, np.nan, var)
    with np.errstate(invalid="ignore", divide="ignore"):
        return mean / np.sqrt(var)


def _rank_rows(a: np.ndarray) -> np.ndarray:
    """Ascending ranks (1..N) row by row; NaN ranks lowest. Ties broken by order."""
    order = np.argsort(np.where(np.isnan(a), -np.inf, a), axis=1, kind="stable")
    ranks = np.empty_like(order)
    n = a.shape[1]
    rows = np.arange(a.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, n + 1)[None, :]
    return ranks


def cscv_pbo(returns: np.ndarray, n_blocks: int = 16) -> PBOResult:
    """Run CSCV on a T x N matrix of per-period returns (one column per trial).

    ``n_blocks`` is S in the paper (even; S=16 gives 12,870 combinations).
    Rows that do not divide evenly into S blocks are trimmed from the end,
    with a warning.
    """
    m = np.asarray(returns, dtype=float)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("returns must be a T x N matrix with N >= 2 trials")
    if n_blocks < 2 or n_blocks % 2 != 0:
        raise ValueError("n_blocks (S) must be an even integer >= 2")
    t_total, n = m.shape
    if t_total < 2 * n_blocks:
        raise ValueError(f"need at least {2 * n_blocks} rows for S={n_blocks}")

    rows_per_block = t_total // n_blocks
    used = rows_per_block * n_blocks
    if used != t_total:
        warnings.warn(
            f"T={t_total} not divisible by S={n_blocks}; trimming last {t_total - used} rows",
            stacklevel=2,
        )
        m = m[:used]

    blocks = m.reshape(n_blocks, rows_per_block, n)
    block_sums = blocks.sum(axis=1)                # S x N
    block_sumsq = (blocks**2).sum(axis=1)          # S x N

    combos = list(combinations(range(n_blocks), n_blocks // 2))
    n_combos = len(combos)
    assert n_combos == comb(n_blocks, n_blocks // 2)
    mask = np.zeros((n_combos, n_blocks), dtype=float)
    for i, c in enumerate(combos):
        mask[i, list(c)] = 1.0

    rows_per_side = rows_per_block * (n_blocks // 2)
    is_sr = _combo_sharpes(block_sums, block_sumsq, mask, rows_per_side)
    oos_sr = _combo_sharpes(block_sums, block_sumsq, 1.0 - mask, rows_per_side)

    winner = np.nanargmax(is_sr, axis=1)
    rows = np.arange(n_combos)
    oos_ranks = _rank_rows(oos_sr)[rows, winner]
    omega = oos_ranks / (n + 1.0)
    logits = np.log(omega / (1.0 - omega))

    is_winner_sr = is_sr[rows, winner]
    oos_winner_sr = oos_sr[rows, winner]

    pbo = float(np.mean(logits <= 0.0))
    slope, intercept = np.polyfit(is_winner_sr, oos_winner_sr, deg=1)
    p_loss = float(np.mean(oos_winner_sr < 0.0))

    return PBOResult(
        pbo=pbo,
        logits=logits,
        is_stats=is_winner_sr,
        oos_stats=oos_winner_sr,
        degradation_slope=float(slope),
        degradation_intercept=float(intercept),
        p_oos_loss=p_loss,
        n_combinations=n_combos,
        n_blocks=n_blocks,
    )
