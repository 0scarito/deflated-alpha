"""Adapters that shape backtest outputs into the T x N trials matrix."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd


def trials_from_returns(
    returns: Mapping[str, Iterable[float]] | Iterable[Iterable[float]] | pd.DataFrame,
) -> pd.DataFrame:
    """Build the T x N trials DataFrame from a dict, list of series, or frame.

    Only periods present in every series are kept: pandas Series are matched on
    their index (dates), plain iterables by position from the start.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.astype(float)
    if not isinstance(returns, Mapping):
        returns = {f"trial_{i}": r for i, r in enumerate(returns)}
    if not returns:
        raise ValueError("no return series provided")
    series = {
        name: r.astype(float) if isinstance(r, pd.Series) else pd.Series(list(r), dtype=float)
        for name, r in returns.items()
    }
    trials = pd.concat(series, axis=1, join="inner")
    if trials.empty:
        raise ValueError("the return series have no period in common")
    return trials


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
