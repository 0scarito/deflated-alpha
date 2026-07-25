"""Bootstrap data-snooping tests — Politis-Romano, White (2000), Hansen (2005).

The size and power numbers asserted here are the ones quoted in the README;
they come from these exact seeded configurations.
"""

import numpy as np
import pytest

from deflated_alpha import reality_check, spa_test, stationary_bootstrap_indices

# --- stationary bootstrap (Politis & Romano 1994) ---------------------------

def test_indices_shape_range_and_length():
    rng = np.random.default_rng(0)
    n_obs, n_boot = 500, 200
    idx = stationary_bootstrap_indices(n_obs, q=0.1, n_boot=n_boot, rng=rng)
    assert idx.shape == (n_boot, n_obs)          # every path has length n_obs
    assert idx.min() >= 0 and idx.max() < n_obs  # indices in range


def test_indices_are_reproducible_under_same_seed():
    a = stationary_bootstrap_indices(300, 0.1, 50, np.random.default_rng(7))
    b = stationary_bootstrap_indices(300, 0.1, 50, np.random.default_rng(7))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("q", [0.05, 0.1, 0.2])
def test_mean_block_length_matches_one_over_q(q):
    rng = np.random.default_rng(123)
    n_obs, n_boot = 2000, 400
    idx = stationary_bootstrap_indices(n_obs, q, n_boot, rng)
    # a step continues the current block iff idx[t] == (idx[t-1] + 1) mod n_obs
    continues = idx[:, 1:] == ((idx[:, :-1] + 1) % n_obs)
    n_blocks = (~continues).sum(axis=1) + 1  # + initial block
    mean_block = n_obs / n_blocks.mean()
    assert mean_block == pytest.approx(1.0 / q, rel=0.15)


def test_invalid_arguments_rejected():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(10, q=0.0, n_boot=5, rng=rng)
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(10, q=1.5, n_boot=5, rng=rng)


# --- size under the global null (the recentring is what makes this work) -----

def test_size_is_controlled_under_the_global_null():
    """iid zero-mean returns: p-values ~ uniform, so mean p is high and the
    0.05 rejection rate is small. A naive max-t with no recentring would give
    p ~ 0 here; that it does not is the point of White/Hansen recentring."""
    n_seeds, t_obs, n_strat, n_boot = 50, 750, 8, 499
    rc_p, spa_p = [], []
    rc_rej = spa_rej = 0
    for s in range(n_seeds):
        r = np.random.default_rng(2000 + s).normal(0.0, 0.01, size=(t_obs, n_strat))
        rc = reality_check(r, n_boot=n_boot, seed=s)
        sp = spa_test(r, n_boot=n_boot, seed=s)
        rc_p.append(rc.p_value)
        spa_p.append(sp.p_value_consistent)
        rc_rej += rc.p_value < 0.05
        spa_rej += sp.p_value_consistent < 0.05

    assert np.mean(rc_p) > 0.3          # not systematically ~0
    assert np.mean(spa_p) > 0.3
    assert rc_rej / n_seeds <= 0.15     # roughly nominal 5% size
    assert spa_rej / n_seeds <= 0.15


# --- power: a real edge is detected -----------------------------------------

def test_power_detects_the_injected_edge():
    t_obs, n_strat, edge = 1000, 15, 4
    r = np.random.default_rng(7).normal(0.0, 0.01, size=(t_obs, n_strat))
    r[:, edge] = np.random.default_rng(8).normal(0.0015, 0.01, size=t_obs)
    rc = reality_check(r, n_boot=999, seed=0)
    sp = spa_test(r, n_boot=999, seed=0)
    assert rc.p_value < 0.05 and rc.best_strategy == edge
    assert sp.p_value_consistent < 0.05 and sp.best_strategy == edge


# --- Hansen's ordering p_lower <= p_consistent <= p_upper --------------------

def test_spa_pvalue_ordering():
    # a spread of means, several negative, so the three recentrings differ
    rng = np.random.default_rng(3)
    t_obs, n_strat = 800, 20
    r = rng.normal(0.0, 0.01, size=(t_obs, n_strat))
    r[:, 0] += 0.0008   # one mild winner
    r[:, 1] -= 0.0010   # some genuine losers
    r[:, 2] -= 0.0006
    sp = spa_test(r, n_boot=500, seed=1)
    assert sp.p_value_lower <= sp.p_value_consistent <= sp.p_value_upper


def test_zero_variance_column_is_guarded():
    r = np.random.default_rng(5).normal(0.0, 0.01, size=(300, 6))
    r[:, 2] = 0.0  # constant column -> omega_k = 0, must be dropped not crash
    sp = spa_test(r, n_boot=200, seed=0)
    rc = reality_check(r, n_boot=200, seed=0)
    assert np.isfinite(sp.p_value_consistent)
    assert np.isfinite(rc.p_value)
    assert sp.best_strategy != 2
