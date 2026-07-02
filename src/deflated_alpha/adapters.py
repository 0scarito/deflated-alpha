"""Adapters that shape backtest outputs into the T x N trials matrix."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd


def trials_from_returns(
    returns: Mapping[str, Iterable[float]] | Iterable[Iterable[float]] | pd.DataFrame,
) -> pd.DataFrame:
    """Build the T x N trials DataFrame from a dict, list of series, or frame.

    Series of unequal length are aligned on their index (DataFrame/dict of
    Series) or truncated to the shortest (plain iterables).
    """
    if isinstance(returns, pd.DataFrame):
        return returns.astype(float)
    if isinstance(returns, Mapping):
        return pd.DataFrame({k: pd.Series(list(v), dtype=float) for k, v in returns.items()})
    series = [np.asarray(list(r), dtype=float) for r in returns]
    if not series:
        raise ValueError("no return series provided")
    t = min(len(s) for s in series)
    data = {f"trial_{i}": s[:t] for i, s in enumerate(series)}
    return pd.DataFrame(data)


def from_vectorbt(portfolio) -> pd.DataFrame:
    """Extract the trials matrix from a vectorbt ``Portfolio`` object.

    vectorbt is an optional dependency: any Portfolio whose ``returns()``
    yields a T x N DataFrame (one column per parameter combination) works.
    """
    try:
        returns = portfolio.returns()
    except AttributeError as exc:  # pragma: no cover - depends on vectorbt
        raise TypeError(
            "expected a vectorbt Portfolio (needs a .returns() method); "
            "install vectorbt and pass the Portfolio from your parameter sweep"
        ) from exc
    df = pd.DataFrame(returns)
    if df.shape[1] < 2:
        raise ValueError(
            "the Portfolio has a single column; audit needs the FULL parameter "
            "sweep (every trial), not just the selected strategy"
        )
    return df.astype(float)
