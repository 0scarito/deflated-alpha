import numpy as np
import pytest
from scipy import stats

from deflated_alpha import min_track_record_length, probabilistic_sharpe_ratio


def test_psr_normal_case_matches_closed_form():
    """With skew 0 / kurt 3 the denominator reduces to sqrt(1 + SR^2/2)."""
    sr, sr0, t = 0.1, 0.0, 500
    expected = stats.norm.cdf(sr * np.sqrt(t - 1) / np.sqrt(1 + 0.5 * sr**2))
    assert probabilistic_sharpe_ratio(sr, sr0, t) == pytest.approx(expected, rel=1e-12)


def test_psr_at_benchmark_is_half():
    assert probabilistic_sharpe_ratio(0.05, 0.05, 1000) == pytest.approx(0.5)


def test_psr_increases_with_sample_length():
    p_short = probabilistic_sharpe_ratio(0.1, 0.0, 100)
    p_long = probabilistic_sharpe_ratio(0.1, 0.0, 2000)
    assert p_long > p_short


def test_negative_skew_hurts():
    base = probabilistic_sharpe_ratio(0.1, 0.0, 500, skew=0.0, kurt=3.0)
    skewed = probabilistic_sharpe_ratio(0.1, 0.0, 500, skew=-2.0, kurt=3.0)
    assert skewed < base


def test_fat_tails_hurt():
    base = probabilistic_sharpe_ratio(0.1, 0.0, 500, skew=0.0, kurt=3.0)
    fat = probabilistic_sharpe_ratio(0.1, 0.0, 500, skew=0.0, kurt=12.0)
    assert fat < base


def test_min_track_record_self_consistent():
    """PSR evaluated at exactly MinTRL observations equals 1 - alpha."""
    sr, sr0, skew, kurt, alpha = 0.08, 0.02, -0.5, 5.0, 0.05
    t_star = min_track_record_length(sr, sr0, skew, kurt, alpha)
    psr = probabilistic_sharpe_ratio(sr, sr0, t_star, skew, kurt)
    assert psr == pytest.approx(1 - alpha, abs=1e-9)


def test_min_track_record_unattainable():
    assert np.isnan(min_track_record_length(0.02, 0.05))
