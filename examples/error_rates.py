"""How often the audit is right, and why gallery case (b) fools two tests.

Run:  python examples/error_rates.py   (a few minutes)
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from gallery import _sma_trials

from deflated_alpha import audit
from deflated_alpha.bootstrap import spa_test
from deflated_alpha.cli import noise_trials
from deflated_alpha.sharpe import annualized_sharpe

N_SEEDS = 100


def benchmark_effect() -> None:
    """Case (b) against zero, then against holding the underlying."""
    trials, r, price = _sma_trials(seed=21, t_obs=1000, sigma=0.01)
    x = trials.to_numpy()
    print(f"underlying: {price[-1] / 100 - 1:+.0%}, annualized SR {annualized_sharpe(r):.2f}")
    print(f"SPA p vs zero:         {spa_test(x).p_value:.3f}")
    print(f"SPA p vs buy-and-hold: {spa_test(x, benchmark=r).p_value:.3f}")


def sma_walks() -> None:
    reports = [audit(_sma_trials(s, 1000, 0.01)[0], n_blocks=10) for s in range(N_SEEDS)]
    passes = sum(a.dsr.dsr >= 0.95 for a in reports)
    print(f"SMA grids on random walks: {dict(Counter(a.verdict for a in reports))}, "
          f"DSR passes {passes}/{N_SEEDS}")


def verdicts(n_trials: int, true_sr_ann: float, t_obs: int = 1250) -> Counter:
    """Verdicts over N_SEEDS datasets where only column 0 may have an edge."""
    out: Counter = Counter()
    for seed in range(N_SEEDS):
        x = noise_trials(t_obs, n_trials, seed).to_numpy(copy=True)
        x[:, 0] += 0.01 * true_sr_ann / np.sqrt(252)
        out[audit(x, n_blocks=10).verdict] += 1
    return out


if __name__ == "__main__":
    benchmark_effect()
    sma_walks()
    print("100 noise strategies:        ", dict(verdicts(100, 0.0)))
    for sr in (1.0, 2.0):
        print(f"20 strategies, one true SR {sr}:", dict(verdicts(20, sr)))
