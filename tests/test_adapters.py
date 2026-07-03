"""Adapters — including the vectorbt duck-type contract via a stub Portfolio."""

import numpy as np
import pandas as pd
import pytest

from deflated_alpha import audit, from_vectorbt


class StubPortfolio:
    """Anything exposing .returns() -> T x N frame satisfies the adapter."""

    def __init__(self, frame):
        self._frame = frame

    def returns(self):
        return self._frame


def _sweep_frame(n=6, t=400, seed=5):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0, 0.01, size=(t, n)),
        columns=pd.MultiIndex.from_product([["ma_cross"], range(n)]),
    )


def test_from_vectorbt_extracts_frame():
    df = from_vectorbt(StubPortfolio(_sweep_frame()))
    assert df.shape == (400, 6)
    assert df.dtypes.eq(float).all()


def test_from_vectorbt_feeds_audit_end_to_end():
    report = audit(from_vectorbt(StubPortfolio(_sweep_frame())), n_blocks=4)
    assert report.n_trials == 6
    assert report.verdict in ("LIKELY_REAL", "INCONCLUSIVE", "LIKELY_OVERFIT")


def test_from_vectorbt_rejects_single_column():
    single = _sweep_frame().iloc[:, [0]]
    with pytest.raises(ValueError, match="FULL parameter"):
        from_vectorbt(StubPortfolio(single))


def test_from_vectorbt_rejects_non_portfolio():
    with pytest.raises(TypeError, match="vectorbt Portfolio"):
        from_vectorbt(object())
