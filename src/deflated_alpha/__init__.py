"""deflated-alpha: audit backtests for overfitting.

Deflated Sharpe Ratio, Probability of Backtest Overfitting (CSCV), Harvey-Liu
multiple-testing haircuts and bootstrap data-snooping tests (White's Reality
Check / Hansen's SPA), behind one ``audit()`` call.
"""

from .adapters import from_vectorbt, trials_from_returns
from .audit import AuditReport, Check, Thresholds, audit
from .bootstrap import (
    RCResult,
    SPAResult,
    reality_check,
    spa_test,
    stationary_bootstrap_indices,
)
from .dsr import DSRResult, deflated_sharpe_ratio, dsr_from_trials, expected_max_sharpe
from .haircuts import HaircutResult, adjust_pvalues, haircut_sharpe, sharpe_pvalue
from .pbo import PBOResult, cscv_pbo
from .psr import min_track_record_length, probabilistic_sharpe_ratio
from .sharpe import annualized_sharpe, return_moments, sharpe_ratio
from .trials import EffectiveTrials, effective_trials

__version__ = "0.3.0"

__all__ = [
    "AuditReport",
    "Check",
    "DSRResult",
    "EffectiveTrials",
    "HaircutResult",
    "PBOResult",
    "RCResult",
    "SPAResult",
    "Thresholds",
    "effective_trials",
    "adjust_pvalues",
    "annualized_sharpe",
    "audit",
    "cscv_pbo",
    "deflated_sharpe_ratio",
    "dsr_from_trials",
    "expected_max_sharpe",
    "from_vectorbt",
    "haircut_sharpe",
    "min_track_record_length",
    "probabilistic_sharpe_ratio",
    "reality_check",
    "return_moments",
    "sharpe_pvalue",
    "sharpe_ratio",
    "spa_test",
    "stationary_bootstrap_indices",
    "trials_from_returns",
]
