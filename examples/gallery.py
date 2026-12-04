"""Worked-example gallery: three backtests, one audit, three verdicts.

Each case runs the full ``audit()`` (all four schools, bootstrap included),
prints a one-line verdict, and writes a committed chart to ``examples/``:

(a) best-of-100 pure-noise strategies      -> LIKELY_OVERFIT
(b) SMA-crossover grid on a zero-drift walk -> LIKELY_OVERFIT (THE classic)
(c) a family holding one genuine edge        -> LIKELY_REAL (control)

Run:  python examples/gallery.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from deflated_alpha import audit
from deflated_alpha._plots import plot_trial_distribution
from deflated_alpha.cli import noise_trials
from deflated_alpha.sharpe import annualized_sharpe

GREEN, RED = "#39d353", "#f85149"


def _summary(tag: str, report) -> None:
    best_sr = report.observed_sr_ann
    line = (
        f"[{tag}] verdict={report.verdict}  best={report.candidate}  "
        f"annSR={best_sr:.2f}  DSR={report.dsr.dsr:.3f}  PBO={report.pbo.pbo:.3f}"
    )
    if report.spa is not None:
        line += (
            f"  SPA_p={report.spa.p_value_consistent:.3f}"
            f"  RC_p={report.reality_check.p_value:.3f}"
        )
    print(line)


def case_noise() -> None:
    """(a) 100 configurations, zero true skill anywhere."""
    report = audit(noise_trials(), n_blocks=10, bootstrap=True, n_boot=1000)
    _summary("a noise", report)
    plot_trial_distribution(report, save_path="examples/gallery_noise.png")


def _sma_trials(seed: int, t_obs: int, sigma: float):
    """A grid of SMA-crossover strategies on one zero-drift geometric walk."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, sigma, size=t_obs)  # zero-drift log returns -> no real edge
    price = 100.0 * np.exp(np.cumsum(r))
    s = pd.Series(price)
    cols: dict[str, np.ndarray] = {}
    for fast in (5, 10, 15, 20, 30, 40, 50):
        for slow in (50, 75, 100, 125, 150, 200, 250):
            if fast >= slow:
                continue
            pos = (s.rolling(fast).mean() > s.rolling(slow).mean()).astype(float)
            cols[f"sma_{fast}_{slow}"] = pos.shift(1).fillna(0.0).to_numpy() * r
    return pd.DataFrame(cols), r, price


def case_sma_crossover() -> None:
    """(b) The classic: overfit a moving-average crossover to pure noise."""
    trials, r, price = _sma_trials(seed=21, t_obs=1000, sigma=0.01)
    report = audit(trials, n_blocks=10, bootstrap=True, n_boot=1000)
    _summary("b sma  ", report)

    best = report.candidate
    best_ret = trials[best].to_numpy()
    equity = np.cumprod(1.0 + best_ret)
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        print("(matplotlib not installed; skipping chart)")
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax1.plot(price / price[0], color="#8b949e", linewidth=1.2)
    ax1.set_ylabel("underlying (zero drift)")
    ax1.set_title(
        f"Best SMA crossover ({best}) on a driftless random walk — "
        f"annualized SR {annualized_sharpe(best_ret):.2f}, verdict {report.verdict}"
    )
    ax2.plot(equity, color=GREEN, linewidth=1.6, label="best crossover equity")
    ax2.axhline(1.0, color=RED, linestyle="--", linewidth=1.0)
    ax2.set_ylabel("strategy equity")
    ax2.set_xlabel("trading day")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig("examples/gallery_sma_crossover.png", dpi=150)


def case_genuine() -> None:
    """(c) Control: one strategy really does have an edge, and it passes."""
    t_obs = 2520
    rng = np.random.default_rng(20260725)
    control = pd.DataFrame(
        rng.normal(0.0, 0.01, size=(t_obs, 19)), columns=[f"config_{i:03d}" for i in range(19)]
    )
    control["genuine_edge"] = rng.normal(0.0012, 0.01, size=t_obs)  # ~1.9 annualized SR
    report = audit(control, n_blocks=10, bootstrap=True, n_boot=1000)
    _summary("c real ", report)
    plot_trial_distribution(report, save_path="examples/gallery_genuine.png")


def main() -> None:
    print("=" * 72)
    print("deflated-alpha gallery — three backtests, one audit")
    print("=" * 72)
    case_noise()
    case_sma_crossover()
    case_genuine()
    print("charts written to examples/gallery_*.png")


if __name__ == "__main__":
    main()
