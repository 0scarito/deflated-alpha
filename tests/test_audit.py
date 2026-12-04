import numpy as np
import pandas as pd
import pytest

from deflated_alpha import Thresholds, audit, trials_from_returns
from deflated_alpha.audit import LIKELY_OVERFIT, LIKELY_REAL


def _noise_trials(n_obs=1260, n_trials=100, seed=42):
    rng = np.random.default_rng(seed)
    cols = {f"strat_{i:03d}": rng.normal(0.0, 0.01, n_obs) for i in range(n_trials)}
    return pd.DataFrame(cols)


def test_pure_noise_flagged_overfit():
    report = audit(_noise_trials(), n_blocks=10)
    assert report.verdict == LIKELY_OVERFIT
    assert report.dsr.dsr < 0.95
    # the selection-bias checks must not all pass on pure noise
    statuses = {c.name: c.status for c in report.checks}
    assert statuses["Deflated Sharpe Ratio"] == "fail"
    assert statuses["Harvey-Liu adjusted p (BHY)"] == "fail"


def test_genuine_edge_passes():
    df = _noise_trials(n_obs=2520, n_trials=20, seed=9)
    df["real_deal"] = np.random.default_rng(1).normal(0.0012, 0.01, 2520)  # SR ~ 1.9 ann
    report = audit(df, n_blocks=10)
    assert report.candidate == "real_deal"
    assert report.verdict == LIKELY_REAL
    assert report.dsr.dsr > 0.95


def test_candidate_selection_defaults_to_best():
    df = _noise_trials(n_trials=5, seed=3)
    report = audit(df, n_blocks=4)
    srs = df.apply(lambda c: c.mean() / c.std(ddof=1))
    assert report.candidate == srs.idxmax()


def test_explicit_candidate_by_name_and_position():
    df = _noise_trials(n_trials=5, seed=3)
    by_name = audit(df, candidate="strat_002", n_blocks=4)
    by_pos = audit(df, candidate=2, n_blocks=4)
    assert by_name.candidate == by_pos.candidate == "strat_002"


def test_markdown_report_contains_key_fields():
    report = audit(_noise_trials(n_trials=10), n_blocks=4)
    md = report.to_markdown()
    assert "Verdict" in md
    assert "Deflated Sharpe Ratio" in md
    assert "PBO" in md
    assert "Harvey-Liu" in md


def test_thresholds_are_configurable():
    lenient = Thresholds(dsr_pass=0.0, dsr_warn=0.0, pbo_pass=1.0, pbo_warn=1.0,
                         p_loss_pass=1.0, p_loss_warn=1.0)
    report = audit(_noise_trials(n_trials=10), n_blocks=4, thresholds=lenient)
    dsr_check = next(c for c in report.checks if "Deflated" in c.name)
    assert dsr_check.status == "pass"


def test_needs_at_least_two_trials():
    with pytest.raises(ValueError):
        audit(pd.DataFrame({"only_one": np.random.default_rng(0).normal(size=100)}))


def test_trials_from_returns_shapes():
    d = trials_from_returns({"a": [0.1, 0.2, 0.3], "b": [0.0, -0.1, 0.05]})
    assert d.shape == (3, 2)
    lst = trials_from_returns([[0.1, 0.2, 0.3, 0.4], [0.0, -0.1, 0.05]])
    assert lst.shape == (3, 2)  # truncated to shortest series


def test_trials_from_returns_matches_series_on_dates():
    days = pd.date_range("2026-01-01", periods=4)
    a = pd.Series([0.1, 0.2, 0.3], index=days[:3])
    b = pd.Series([0.02, 0.03, 0.04], index=days[1:])  # starts one day later
    out = trials_from_returns({"a": a, "b": b})
    assert list(out.index) == list(days[1:3])
    assert out["a"].tolist() == [0.2, 0.3]
    assert out["b"].tolist() == [0.02, 0.03]
    with pytest.raises(ValueError, match="in common"):
        trials_from_returns({"a": a.iloc[:1], "b": b})
