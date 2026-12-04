"""Command line interface: ``deflated-alpha audit <csv>`` and ``deflated-alpha demo``.

``audit`` reads a wide T x N returns CSV (header = strategy names, one row per
period) and prints the full :func:`deflated_alpha.audit.audit` report. ``demo``
runs a packaged, self-contained example (100 zero-skill configurations on five
years of daily noise) so the toolkit can be exercised without any data.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from .audit import audit


def noise_trials(n_obs: int = 1250, n_trials: int = 100, seed: int = 20260613) -> pd.DataFrame:
    """Daily returns of strategies with no skill. The defaults are the README example."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0.0, 0.01, size=(n_obs, n_trials)),
        columns=[f"config_{i:03d}" for i in range(n_trials)],
    )


def _read_trials(path: str) -> pd.DataFrame:
    """Read a wide T x N returns CSV, dropping non-numeric columns such as dates."""
    df = pd.read_csv(path).select_dtypes(include="number")
    if df.shape[1] < 2 or df.shape[0] < 2:
        raise ValueError(
            "need a wide T x N CSV with at least 2 numeric strategy columns "
            "(header = strategy names) and 2 rows of per-period returns"
        )
    return df


def _run_audit(args: argparse.Namespace) -> int:
    try:
        report = audit(
            _read_trials(args.csv),
            periods_per_year=args.periods_per_year,
            n_blocks=args.n_blocks,
            bootstrap=args.bootstrap,
            n_boot=args.n_boot,
        )
    except FileNotFoundError:
        print(f"error: file not found: {args.csv}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:  # pandas parsing errors are ValueErrors
        print(f"error: {args.csv}: {exc}", file=sys.stderr)
        return 2
    print(report.to_markdown())
    return 0


def _run_demo(args: argparse.Namespace) -> int:
    report = audit(noise_trials(), n_blocks=10, bootstrap=True, n_boot=args.n_boot)
    print("deflated-alpha demo: 100 strategies with no skill, 5 years of daily noise\n")
    print(report.to_markdown())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deflated-alpha",
        description="Audit backtests for overfitting (DSR, PBO/CSCV, Harvey-Liu, "
        "White RC / Hansen SPA).",
    )
    sub = parser.add_subparsers(dest="command")

    p_audit = sub.add_parser("audit", help="audit a wide T x N returns CSV")
    p_audit.add_argument("csv", help="path to a T x N CSV (header = strategy names)")
    p_audit.add_argument("--periods-per-year", type=int, default=252,
                         help="return frequency (252 daily, 12 monthly); default 252")
    p_audit.add_argument("--n-blocks", type=int, default=16,
                         help="CSCV block count S, even; default 16")
    p_audit.add_argument("--bootstrap", action="store_true",
                         help="also run White's Reality Check + Hansen's SPA")
    p_audit.add_argument("--n-boot", type=int, default=1000,
                         help="bootstrap resamples when --bootstrap is set; default 1000")
    p_audit.set_defaults(func=_run_audit)

    p_demo = sub.add_parser("demo", help="run the packaged noise-vs-nothing demo")
    p_demo.add_argument("--n-boot", type=int, default=1000,
                        help="bootstrap resamples for the demo; default 1000")
    p_demo.set_defaults(func=_run_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help(sys.stderr)
        return 2
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
