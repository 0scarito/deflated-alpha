"""Optional matplotlib chart: the trial-SR distribution vs the expected max."""

from __future__ import annotations

import numpy as np


def plot_trial_distribution(
    trial_srs_ann: np.ndarray,
    expected_max_sr_ann: float,
    observed_sr_ann: float,
    dsr: float,
    save_path: str | None = None,
):
    """Histogram of annualized trial SRs with the DSR story annotated."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting requires matplotlib: pip install deflated-alpha[plot]") from exc

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(trial_srs_ann, bins=30, color="#39d353", alpha=0.55, edgecolor="#161b22")
    ax.axvline(
        expected_max_sr_ann,
        color="#f85149",
        linestyle="--",
        linewidth=2,
        label=f"expected max of unskilled trials ({expected_max_sr_ann:.2f})",
    )
    ax.axvline(
        observed_sr_ann,
        color="#1f6feb",
        linewidth=2,
        label=f"selected strategy ({observed_sr_ann:.2f})",
    )
    ax.set_xlabel("annualized Sharpe ratio")
    ax.set_ylabel("trials")
    ax.set_title(f"Best-of-N selection bias — DSR = {dsr:.1%}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
