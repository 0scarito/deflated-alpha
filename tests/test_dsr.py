"""DSR tests anchored to the numerical example in Bailey & Lopez de Prado
(2014), 'The Deflated Sharpe Ratio', JPM 40(5): N=100 trials with SR variance
1/500, T=1250 daily observations, skewness -3, raw kurtosis 10, annualized SR
2.5 (250 obs/year) -> DSR = 0.9004. With N=46, DSR = 0.9505. With normal
returns (skew 0, kurt 3), DSR = 0.95 at N=88."""

import numpy as np
import pytest

from deflated_alpha import deflated_sharpe_ratio, dsr_from_trials, expected_max_sharpe

PAPER = dict(
    observed_sr=2.5 / np.sqrt(250.0),  # non-annualized, 250 obs per year
    n_obs=1250,
    trials_sr_variance=1.0 / 500.0,
    skew=-3.0,
    kurt=10.0,
)


def test_paper_example_n100():
    res = deflated_sharpe_ratio(n_trials=100, **PAPER)
    assert res.dsr == pytest.approx(0.9004, abs=5e-4)


def test_paper_example_n46():
    res = deflated_sharpe_ratio(n_trials=46, **PAPER)
    assert res.dsr == pytest.approx(0.9505, abs=5e-4)


def test_paper_example_normal_returns_n88():
    res = deflated_sharpe_ratio(
        observed_sr=PAPER["observed_sr"],
        n_obs=1250,
        n_trials=88,
        trials_sr_variance=1.0 / 500.0,
        skew=0.0,
        kurt=3.0,
    )
    assert res.dsr == pytest.approx(0.9505, abs=1e-3)


def test_expected_max_sharpe_increases_with_trials():
    v = 0.01
    values = [expected_max_sharpe(v, n) for n in (2, 10, 100, 1000)]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_expected_max_sharpe_scales_with_dispersion():
    assert expected_max_sharpe(0.04, 50) == pytest.approx(
        2 * expected_max_sharpe(0.01, 50), rel=1e-12
    )


def test_more_trials_lower_dsr():
    d_small = deflated_sharpe_ratio(n_trials=10, **PAPER).dsr
    d_large = deflated_sharpe_ratio(n_trials=1000, **PAPER).dsr
    assert d_large < d_small


def test_dsr_from_trials_matches_explicit():
    rng = np.random.default_rng(7)
    trial_srs = rng.normal(0.0, np.sqrt(1 / 500), size=100)
    explicit = deflated_sharpe_ratio(
        observed_sr=PAPER["observed_sr"],
        n_obs=1250,
        n_trials=100,
        trials_sr_variance=float(np.var(trial_srs, ddof=1)),
        skew=-3.0,
        kurt=10.0,
    )
    from_vec = dsr_from_trials(trial_srs, PAPER["observed_sr"], 1250, -3.0, 10.0)
    assert from_vec.dsr == pytest.approx(explicit.dsr, rel=1e-12)
