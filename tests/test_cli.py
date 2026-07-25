"""CLI: ``deflated-alpha audit <csv>`` and ``deflated-alpha demo``."""

import numpy as np
import pandas as pd

from deflated_alpha.cli import main


def _write_trials_csv(path, n_obs=300, n_trials=8, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        rng.normal(0.0, 0.01, size=(n_obs, n_trials)),
        columns=[f"strat_{i}" for i in range(n_trials)],
    )
    df.to_csv(path, index=False)
    return path


def test_audit_subcommand_with_bootstrap(tmp_path, capsys):
    csv = _write_trials_csv(tmp_path / "trials.csv")
    code = main(["audit", str(csv), "--bootstrap", "--n-boot", "300", "--n-blocks", "10"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Verdict" in out
    assert "LIKELY_" in out
    # the bootstrap line reports a data-snooping p-value
    assert "Reality Check p" in out
    assert "SPA p" in out


def test_audit_subcommand_without_bootstrap_has_no_bootstrap_line(tmp_path, capsys):
    csv = _write_trials_csv(tmp_path / "trials.csv")
    code = main(["audit", str(csv), "--n-blocks", "10"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Verdict" in out
    assert "Reality Check" not in out


def test_demo_subcommand_runs(capsys):
    code = main(["demo", "--n-boot", "200"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Verdict" in out
    assert "SPA p" in out


def test_missing_file_reports_error(tmp_path, capsys):
    code = main(["audit", str(tmp_path / "nope.csv")])
    err = capsys.readouterr().err
    assert code == 2
    assert "not found" in err


def test_single_column_csv_is_rejected(tmp_path, capsys):
    path = tmp_path / "one.csv"
    pd.DataFrame({"only": np.zeros(50)}).to_csv(path, index=False)
    code = main(["audit", str(path)])
    err = capsys.readouterr().err
    assert code == 2
    assert "2 numeric strategy" in err


def test_no_subcommand_returns_nonzero(capsys):
    code = main([])
    assert code == 2
