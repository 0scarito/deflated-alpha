"""Optional matplotlib chart: the trial-SR distribution vs the expected max."""

from __future__ import annotations

from .audit import AuditReport


def plot_trial_distribution(report: AuditReport, save_path: str | None = None):
    """Histogram of every trial's annualized SR, the winner, and the expected max."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting requires matplotlib: pip install deflated-alpha[plot]") from exc

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(report.trial_srs_ann, bins=30, color="#39d353", alpha=0.55, edgecolor="#161b22")
    ax.axvline(
        report.expected_max_sr_ann,
        color="#f85149",
        linestyle="--",
        linewidth=2,
        label=f"expected max of unskilled trials ({report.expected_max_sr_ann:.2f})",
    )
    ax.axvline(
        report.observed_sr_ann,
        color="#1f6feb",
        linewidth=2,
        label=f"selected strategy ({report.observed_sr_ann:.2f})",
    )
    ax.set_xlabel("annualized Sharpe ratio")
    ax.set_ylabel("trials")
    ax.set_title(f"Best-of-N selection bias — DSR = {report.dsr.dsr:.1%}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
