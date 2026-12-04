# Changelog

## Unreleased

- **Fixed** `trials_from_returns`: pandas Series in a dict or list were matched by
  position, so series starting on different dates were misaligned. They are now
  matched on their index, keeping only the periods all series share.
- **Fixed** the Deflated Sharpe label, which read "P(true SR > 0)"; the threshold
  is the expected best of N unskilled trials. The numbers are unchanged.
- Simplified `audit()` (checks and verdict are separate functions), the bootstrap
  tests (one shared resampling step) and the CLI. `AuditReport` now carries
  `trial_srs_ann`.
- The README, `deflated-alpha demo` and gallery case (a) use the same dataset.
  Removed `examples/demo_100_strategies.py`, which duplicated the gallery.
- Added `examples/error_rates.py`.

## 0.3.0 — 2026-07-25

- **Bootstrap data-snooping tests** (`deflated_alpha.bootstrap`) — the second
  school of the literature, the resampling counterpart to the DSR:
  - `stationary_bootstrap_indices()` — Politis & Romano (1994); geometric blocks
    with mean length 1/q, wrapped circularly.
  - `reality_check()` — White's (2000) Reality Check for Data Snooping. The
    recentring `V*_b = max_k sqrt(T)·(f_bar*_bk − f_bar_k)` is the crux.
  - `spa_test()` — Hansen's (2005) Test for Superior Predictive Ability:
    studentised, floored at zero, with lower / consistent / upper p-values
    obeying `p_lower ≤ p_consistent ≤ p_upper` (consistent is recommended).
  Validated by simulation: correct size under the global null (mean p ≈ 0.54 RC
  / 0.53 SPA, ~2–4% rejection at 5%) and power against an injected edge (p ≈ 0.003).
- **`audit(..., bootstrap=True)`** adds a "Bootstrap reality check (White/Hansen)"
  check and a report line, and attaches the raw `reality_check` / `spa` results.
  Default stays `False`, so existing behavior and tests are unchanged.
- **CLI** (`deflated-alpha` console script): `audit <csv>` reads a wide T × N
  returns CSV and prints the report (`--periods-per-year`, `--n-blocks`,
  `--bootstrap`, `--n-boot`); `demo` runs a packaged, data-free example.
- **Examples gallery** (`examples/gallery.py`): three worked backtests through
  one audit — best-of-100 noise, an SMA-crossover grid on a driftless random
  walk (the classic overfit), and a genuine-edge control — each writing a
  committed chart. Real verdicts are quoted in the README.

## 0.2.0 — 2026-07-03

- **Effective (implied independent) trials** — `effective_trials()` implements
  Appendix 3 of the DSR paper: equal-weighted average trial correlation (eq. 8)
  interpolated into an implied independent count N̂ = ρ̄ + (1−ρ̄)·M (eq. 9).
  `audit()` now deflates against N̂ by default (`use_effective_trials=False`
  restores raw-count behavior); the report shows observed → effective counts.
- `expected_max_sharpe` accepts fractional N and collapses to the trials' mean
  at N ≤ 1 (no selection effect from a single trial).
- vectorbt adapter contract covered by tests (stub Portfolio duck-type).
- PyPI release workflow (`release.yml`, trusted publishing) + `RELEASING.md`.

## 0.1.0 — 2026-07-02

- Initial release: PSR, MinTRL, Deflated Sharpe Ratio, PBO via CSCV,
  Harvey-Liu haircuts (Bonferroni/Holm/BHY), `audit()` report with verdict,
  numpy/pandas + vectorbt adapters, demo, CI. All formulas validated against
  the source papers' published examples.
