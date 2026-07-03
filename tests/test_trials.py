"""Effective (implied independent) trials — DSR paper Appendix 3, eq. 8-9."""

import numpy as np
import pytest

from deflated_alpha import effective_trials, expected_max_sharpe


def test_independent_trials_keep_full_count():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 0.01, size=(5000, 10))  # long T so rho_bar ~ 0
    res = effective_trials(m)
    assert res.n_observed == 10
    assert res.avg_correlation < 0.05
    assert res.n_effective > 9.0


def test_identical_trials_collapse_to_one():
    rng = np.random.default_rng(1)
    col = rng.normal(0, 0.01, size=500)
    m = np.column_stack([col] * 8)
    res = effective_trials(m)
    assert res.avg_correlation == pytest.approx(1.0)
    assert res.n_effective == pytest.approx(1.0)


def test_interpolation_formula_eq9():
    """N_hat = rho_bar + (1 - rho_bar) * M, checked on a constructed rho."""
    rng = np.random.default_rng(2)
    t, m_count = 20_000, 6
    common = rng.normal(0, 1, size=(t, 1))
    noise = rng.normal(0, 1, size=(t, m_count))
    m = 0.6 * common + 0.8 * noise  # pairwise correlation = 0.36
    res = effective_trials(m)
    assert res.avg_correlation == pytest.approx(0.36, abs=0.02)
    expected = res.avg_correlation + (1 - res.avg_correlation) * m_count
    assert res.n_effective == pytest.approx(expected, rel=1e-12)


def test_negative_avg_correlation_clipped():
    # two perfectly anti-correlated columns: rho_bar = -1 -> clipped to 0 -> N=M
    x = np.linspace(-1, 1, 100)
    m = np.column_stack([x, -x])
    res = effective_trials(m)
    assert res.avg_correlation == 0.0
    assert res.n_effective == 2.0


def test_single_trial_threshold_collapses():
    """With N=1 there is no selection bias: expected max = trials mean (0)."""
    assert expected_max_sharpe(0.01, 1.0) == 0.0
    assert expected_max_sharpe(0.01, 1.0, trials_sr_mean=0.05) == 0.05


def test_fractional_n_monotone():
    v = 0.01
    vals = [expected_max_sharpe(v, n) for n in (1.5, 3.7, 10.2, 99.9)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
