"""deflated-alpha: audit backtests for overfitting.

Deflated Sharpe Ratio, Probability of Backtest Overfitting (CSCV) and
Harvey-Liu multiple-testing haircuts, behind one ``audit()`` call.
"""

from .adapters import from_vectorbt, trials_from_returns
from .audit import AuditReport, Check, Thresholds, audit
from .dsr import DSRResult, deflated_sharpe_ratio, dsr_from_trials, expected_max_sharpe
from .haircuts import HaircutResult, adjust_pvalues, haircut_sharpe, sharpe_pvalue
from .pbo import PBOResult, cscv_pbo
from .psr import min_track_record_length, probabilistic_sharpe_ratio
from .sharpe import annualized_sharpe, return_moments, sharpe_ratio
from .trials import EffectiveTrials, effective_trials

__version__ = "0.2.0"

__all__ = [
    "AuditReport",
    "Check",
    "DSRResult",
    "EffectiveTrials",
    "HaircutResult",
    "PBOResult",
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
    "return_moments",
    "sharpe_pvalue",
    "sharpe_ratio",
    "trials_from_returns",
]
