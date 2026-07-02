import numpy as np
import pytest

from deflated_alpha import cscv_pbo


def test_combination_count_matches_paper():
    """S=16 gives C(16,8) = 12,870 combinations (Bailey et al. 2017)."""
    rng = np.random.default_rng(0)
    m = rng.normal(0, 0.01, size=(160, 5))
    res = cscv_pbo(m, n_blocks=16)
    assert res.n_combinations == 12870
    assert res.logits.shape == (12870,)


def test_pure_noise_pbo_near_half_on_average():
    """With no skill anywhere, E[PBO] is ~0.5. A single dataset's PBO is noisy
    (the CSCV combinations share blocks), so assert on the mean over seeds."""
    vals = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        m = rng.normal(0.0, 0.01, size=(600, 30))
        vals.append(cscv_pbo(m, n_blocks=10).pbo)
    assert 0.35 <= float(np.mean(vals)) <= 0.65


def test_genuine_signal_low_pbo():
    """One strategy with a real edge should keep winning OOS -> low PBO."""
    rng = np.random.default_rng(7)
    m = rng.normal(0.0, 0.01, size=(1000, 20))
    m[:, 3] += 0.004  # strong genuine edge (SR ~ 0.4 per period)
    res = cscv_pbo(m, n_blocks=10)
    assert res.pbo < 0.05
    assert res.p_oos_loss < 0.05


def test_odd_blocks_rejected():
    m = np.random.default_rng(1).normal(size=(100, 4))
    with pytest.raises(ValueError):
        cscv_pbo(m, n_blocks=7)


def test_single_column_rejected():
    m = np.random.default_rng(1).normal(size=(100, 1))
    with pytest.raises(ValueError):
        cscv_pbo(m)


def test_uneven_rows_trimmed_with_warning():
    m = np.random.default_rng(1).normal(size=(103, 4))
    with pytest.warns(UserWarning, match="trimming"):
        res = cscv_pbo(m, n_blocks=4)
    assert res.n_combinations == 6


def test_is_oos_symmetry():
    """CSCV is symmetric: every IS set is someone else's OOS set, so the pooled
    multiset of IS and OOS winner stats comes from the same combinations."""
    rng = np.random.default_rng(3)
    m = rng.normal(0, 0.01, size=(200, 8))
    res = cscv_pbo(m, n_blocks=4)
    assert res.is_stats.shape == res.oos_stats.shape == (6,)
    # IS winner stat is by construction >= the OOS stat of the same column on
    # average under noise (selection bias): weak sanity check
    assert res.is_stats.mean() >= res.oos_stats.mean()
