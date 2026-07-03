# Changelog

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
