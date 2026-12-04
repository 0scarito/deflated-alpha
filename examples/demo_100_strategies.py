"""The pitch, in one script.

A researcher tries 100 random strategy configurations on 5 years of daily
data. None has any real edge, yet the best one shows an annualized Sharpe
of 1.36 — good enough to raise money. deflated-alpha calls the bluff.

A control case with one genuinely skilled strategy shows the audit is not
bound to reject everything: a large edge with a long track record passes.

Run:  python examples/demo_100_strategies.py
"""

import numpy as np
import pandas as pd

from deflated_alpha import audit
from deflated_alpha._plots import plot_trial_distribution
from deflated_alpha.sharpe import sharpe_ratio

T, N = 1250, 100  # 5 years of daily returns, 100 configurations tried
rng = np.random.default_rng(20260613)

# --- case 1: pure noise -----------------------------------------------------
noise = pd.DataFrame(
    rng.normal(0.0, 0.01, size=(T, N)),
    columns=[f"config_{i:03d}" for i in range(N)],
)
report = audit(noise, n_blocks=10)

print("=" * 72)
print("CASE 1 - 100 configurations, zero true skill anywhere")
print("=" * 72)
print(report.to_markdown())
print()

# --- case 2: one genuine edge among 20 trials --------------------------------
T2 = 2520  # 10 years: real edges need track record, that is the point
control = pd.DataFrame(
    rng.normal(0.0, 0.01, size=(T2, 19)),
    columns=[f"config_{i:03d}" for i in range(19)],
)
control["genuine_edge"] = rng.normal(0.0012, 0.01, size=T2)  # ~1.9 annualized SR
control_report = audit(control, n_blocks=10)

print("=" * 72)
print("CASE 2 - same audit, but one strategy has a real edge")
print("=" * 72)
print(control_report.to_markdown())

# --- chart for the README ----------------------------------------------------
trial_srs_ann = noise.apply(lambda c: sharpe_ratio(c.to_numpy()), axis=0).to_numpy() * np.sqrt(252)
plot_trial_distribution(
    trial_srs_ann,
    expected_max_sr_ann=report.expected_max_sr_ann,
    observed_sr_ann=report.observed_sr_ann,
    dsr=report.dsr.dsr,
    save_path="examples/demo_chart.png",
)
print("\nchart saved to examples/demo_chart.png")
