"""The audit: run every anti-overfitting check on a family of backtest trials.

``audit()`` is the main entry point of deflated-alpha. Give it the T x N
matrix of per-period returns from ALL the strategy variations you tried (not
just the winner) and it reports how likely the selected strategy's performance
is to be a statistical fluke.

Thresholds (documented, configurable via ``Thresholds``):

- DSR: pass >= 0.95 (the 95% confidence standard used in Bailey & Lopez de
  Prado 2014), warn >= 0.90, fail below.
- PBO: pass < 0.05 (the Neyman-Pearson-style cutoff suggested in Bailey et
  al. 2017), warn < 0.25 (pragmatic default), fail >= 0.25. Pure noise gives
  PBO around 0.5.
- Degradation slope: warn when negative (IS performance anti-predicts OOS).
- P(OOS loss): pass < 0.10, warn < 0.30, fail above.
- Harvey-Liu: pass when both BHY and the stricter Holm find the winner
  significant at alpha, warn when only BHY does, fail when BHY does not.
- Verdict: LIKELY_OVERFIT when DSR fails or two checks fail, LIKELY_REAL when
  nothing fails and at most one check warns, INCONCLUSIVE otherwise.
- Bootstrap reality check (optional, ``bootstrap=True``): pass when the Hansen
  SPA consistent p-value < alpha, warn when < 2*alpha, fail otherwise. A small
  p-value means the best strategy's edge survives the data-snooping resample.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .bootstrap import RCResult, SPAResult, reality_check, spa_test
from .dsr import DSRResult, dsr_from_trials
from .haircuts import HaircutResult, haircut_sharpe, sharpe_pvalue
from .pbo import PBOResult, cscv_pbo
from .psr import min_track_record_length
from .sharpe import return_moments, sharpe_ratio
from .trials import EffectiveTrials, effective_trials

PASS, WARN, FAIL = "pass", "warn", "fail"

LIKELY_REAL = "LIKELY_REAL"
INCONCLUSIVE = "INCONCLUSIVE"
LIKELY_OVERFIT = "LIKELY_OVERFIT"

_STATUS_ICON = {PASS: "[ok]", WARN: "[warn]", FAIL: "[FAIL]"}


@dataclass(frozen=True)
class Thresholds:
    dsr_pass: float = 0.95
    dsr_warn: float = 0.90
    pbo_pass: float = 0.05
    pbo_warn: float = 0.25
    p_loss_pass: float = 0.10
    p_loss_warn: float = 0.30
    alpha: float = 0.05


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    status: str
    note: str


@dataclass(frozen=True)
class AuditReport:
    candidate: str
    n_trials: int
    n_obs: int
    periods_per_year: int
    observed_sr_ann: float
    expected_max_sr_ann: float
    trial_srs_ann: np.ndarray
    dsr: DSRResult
    pbo: PBOResult
    haircuts: dict[str, HaircutResult]
    min_track_record: float
    verdict: str
    effective: EffectiveTrials | None = None
    checks: list[Check] = field(default_factory=list)
    reality_check: RCResult | None = None
    spa: SPAResult | None = None

    def to_markdown(self) -> str:
        lines = [
            f"## deflated-alpha audit - `{self.candidate}`",
            "",
            f"**Verdict: {self.verdict}**",
            "",
            f"- Trials: {self.n_trials}"
            + (
                f" observed -> {self.effective.n_effective:.1f} effective "
                f"(avg trial correlation {self.effective.avg_correlation:.2f})"
                if self.effective is not None
                else ""
            )
            + f" | Observations: {self.n_obs} ({self.periods_per_year}/year)",
            f"- Observed SR (annualized): {self.observed_sr_ann:.2f}",
            f"- Expected max SR of {self.dsr.n_trials:.1f} unskilled trials (annualized): "
            f"{self.expected_max_sr_ann:.2f}",
            "",
            "| Check | Value | Status | Note |",
            "| --- | --- | --- | --- |",
        ]
        for c in self.checks:
            lines.append(f"| {c.name} | {c.value:.4f} | {c.status} | {c.note} |")
        lines.append("")
        hl = self.haircuts
        lines.append(
            "Harvey-Liu haircut SR (annualized): "
            + ", ".join(
                f"{m} {hl[m].haircut_sr * np.sqrt(self.periods_per_year):.2f}"
                f" ({hl[m].haircut_pct:.0%} cut)"
                for m in ("bonferroni", "holm", "bhy")
            )
        )
        if np.isfinite(self.min_track_record):
            years = self.min_track_record / self.periods_per_year
            lines.append(
                f"Minimum track record to trust this SR at 95%: "
                f"{self.min_track_record:.0f} obs (~{years:.1f} years)"
            )
        else:
            lines.append(
                "Minimum track record: unattainable — the observed SR does not "
                "exceed the expected-max threshold."
            )
        if self.spa is not None and self.reality_check is not None:
            rc, spa = self.reality_check, self.spa
            lines.append(
                f"Bootstrap data-snooping (stationary bootstrap, {spa.n_boot} resamples): "
                f"White Reality Check p = {rc.p_value:.4f}; Hansen SPA p = "
                f"{spa.p_value_consistent:.4f} consistent "
                f"({spa.p_value_lower:.4f} lower / {spa.p_value_upper:.4f} upper); "
                f"best strategy index {spa.best_strategy}."
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        head = f"<AuditReport {self.candidate!r}: {self.verdict}"
        parts = [f" {_STATUS_ICON[c.status]} {c.name}={c.value:.3f}" for c in self.checks]
        return head + " |" + "".join(parts) + ">"


def _status(value: float, good: float, warn: float, higher_is_better: bool) -> str:
    if np.isnan(value):
        return WARN
    if higher_is_better:
        return PASS if value >= good else WARN if value >= warn else FAIL
    return PASS if value < good else WARN if value < warn else FAIL


def _run_checks(
    dsr: DSRResult,
    pbo: PBOResult,
    haircuts: dict[str, HaircutResult],
    rc: RCResult | None,
    spa: SPAResult | None,
    th: Thresholds,
) -> list[Check]:
    """Turn raw test results into pass / warn / fail lines. DSR comes first."""
    slope = pbo.degradation_slope
    slope_note = "OLS of OOS on IS winner performance"
    if slope <= 0 and float(np.mean(pbo.oos_stats)) > 0:
        slope_note = (
            "negative slope but OOS profitable: complementary-halves artifact "
            "when one strategy dominates every split"
        )
    bhy, holm = haircuts["bhy"], haircuts["holm"]
    hl_status = FAIL if not bhy.significant else PASS if holm.significant else WARN

    checks = [
        Check("Deflated Sharpe Ratio", dsr.dsr,
              _status(dsr.dsr, th.dsr_pass, th.dsr_warn, higher_is_better=True),
              f"P(true SR > expected max of {dsr.n_trials:.1f} unskilled trials)"),
        Check("PBO (CSCV)", pbo.pbo,
              _status(pbo.pbo, th.pbo_pass, th.pbo_warn, higher_is_better=False),
              f"P(IS winner <= OOS median) over {pbo.n_combinations} splits"),
        Check("OOS degradation slope", slope, PASS if slope > 0 else WARN, slope_note),
        Check("P(OOS loss)", pbo.p_oos_loss,
              _status(pbo.p_oos_loss, th.p_loss_pass, th.p_loss_warn, higher_is_better=False),
              "P(IS winner loses money out of sample)"),
        Check("Harvey-Liu adjusted p (BHY)", bhy.p_adjusted, hl_status,
              "FDR-adjusted significance across all trials"),
    ]
    if spa is not None and rc is not None:
        p = spa.p_value_consistent
        checks.append(
            Check("Bootstrap reality check (White/Hansen)", p,
                  _status(p, th.alpha, 2.0 * th.alpha, higher_is_better=False),
                  f"Hansen SPA consistent p (White RC p={rc.p_value:.3f}); "
                  "small = best strategy survives data snooping")
        )
    return checks


def _verdict(checks: list[Check]) -> str:
    statuses = [c.status for c in checks]
    if statuses[0] == FAIL or statuses.count(FAIL) >= 2:
        return LIKELY_OVERFIT
    if FAIL not in statuses and statuses.count(WARN) <= 1:
        return LIKELY_REAL
    return INCONCLUSIVE


def audit(
    trials: pd.DataFrame | np.ndarray,
    candidate: str | int | None = None,
    periods_per_year: int = 252,
    n_blocks: int = 16,
    thresholds: Thresholds | None = None,
    use_effective_trials: bool = True,
    bootstrap: bool = False,
    n_boot: int = 1000,
    bootstrap_q: float = 0.1,
) -> AuditReport:
    """Audit a family of backtest trials for overfitting.

    Parameters
    ----------
    trials : T x N per-period returns, one column per strategy variation tried.
    candidate : column to audit (name or position). Default: highest SR column
        — i.e. the strategy a researcher would have selected.
    periods_per_year : return frequency (252 daily, 12 monthly, ...).
    n_blocks : CSCV block count S (even). 16 reproduces the paper's setup.
    use_effective_trials : deflate against the implied independent trial count
        N_hat from the trials' average correlation (DSR paper, Appendix 3)
        instead of the raw column count. Correlated sweeps overstate N, which
        would over-deflate; False disables the correction.
    bootstrap : also run the resampling data-snooping tests — White's Reality
        Check and Hansen's SPA (see :mod:`deflated_alpha.bootstrap`) — over the
        full trials matrix and add a check + report line. Off by default because
        it costs ``O(n_boot * T * N)``.
    n_boot : bootstrap resamples when ``bootstrap=True``.
    bootstrap_q : stationary-bootstrap restart probability (mean block ``1/q``).
    """
    th = thresholds or Thresholds()
    df = pd.DataFrame(trials).astype(float)
    if df.shape[1] < 2:
        raise ValueError("audit needs at least 2 trials; pass every variation you tried")
    n_obs, n_trials = df.shape

    trial_srs = df.apply(lambda col: sharpe_ratio(col.to_numpy()), axis=0).to_numpy()
    if candidate is None:
        cand_pos = int(np.nanargmax(trial_srs))
    elif isinstance(candidate, str):
        cand_pos = int(df.columns.get_loc(candidate))
    else:
        cand_pos = int(candidate)
    cand_name = str(df.columns[cand_pos])
    cand_returns = df.iloc[:, cand_pos].to_numpy()

    observed_sr = trial_srs[cand_pos]
    skew, kurt = return_moments(cand_returns)
    ann = float(np.sqrt(periods_per_year))

    eff = effective_trials(df.to_numpy()) if use_effective_trials else None
    dsr_res = dsr_from_trials(
        trial_srs, observed_sr, n_obs, skew, kurt,
        n_trials=eff.n_effective if eff is not None else None,
    )
    pbo_res = cscv_pbo(df.to_numpy(), n_blocks=n_blocks)
    pvals = np.array([sharpe_pvalue(sr, n_obs) for sr in trial_srs])
    hl = haircut_sharpe(observed_sr, n_obs, pvals, cand_pos, alpha=th.alpha)
    mtrl = min_track_record_length(
        observed_sr, dsr_res.expected_max_sr, skew, kurt, alpha=th.alpha
    )

    rc_res: RCResult | None = None
    spa_res: SPAResult | None = None
    if bootstrap:
        rc_res = reality_check(df.to_numpy(), q=bootstrap_q, n_boot=n_boot)
        spa_res = spa_test(df.to_numpy(), q=bootstrap_q, n_boot=n_boot)
    checks = _run_checks(dsr_res, pbo_res, hl, rc_res, spa_res, th)

    return AuditReport(
        candidate=cand_name,
        n_trials=n_trials,
        n_obs=n_obs,
        periods_per_year=periods_per_year,
        observed_sr_ann=float(observed_sr * ann),
        expected_max_sr_ann=float(dsr_res.expected_max_sr * ann),
        trial_srs_ann=trial_srs * ann,
        dsr=dsr_res,
        pbo=pbo_res,
        haircuts=hl,
        min_track_record=mtrl,
        verdict=_verdict(checks),
        effective=eff,
        checks=checks,
        reality_check=rc_res,
        spa=spa_res,
    )
