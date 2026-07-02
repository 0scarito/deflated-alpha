"""Harvey-Liu adjustments anchored to the published M=6 example in Harvey &
Liu (2015), 'Backtesting', JPM 42(1): ordered p-values
(0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06) give

- Bonferroni: (0.03, 0.054, 0.0768, 0.081, 0.270, 0.36)
- Holm:       (0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09)
- BHY:        (0.0496, 0.0496, 0.0496, 0.0496, 0.06, 0.06), with c(6)=2.45
"""

import numpy as np

from deflated_alpha import adjust_pvalues, haircut_sharpe, sharpe_pvalue

P_PAPER = np.array([0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06])


def test_bonferroni_matches_paper():
    got = adjust_pvalues(P_PAPER, "bonferroni")
    np.testing.assert_allclose(got, [0.03, 0.054, 0.0768, 0.081, 0.270, 0.36], atol=1e-10)


def test_holm_matches_paper():
    got = adjust_pvalues(P_PAPER, "holm")
    np.testing.assert_allclose(got, [0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09], atol=1e-10)


def test_bhy_matches_paper():
    got = adjust_pvalues(P_PAPER, "bhy")
    np.testing.assert_allclose(
        got, [0.0496125, 0.0496125, 0.0496125, 0.0496125, 0.06, 0.06], atol=5e-4
    )


def test_adjustments_preserve_input_order():
    shuffled = P_PAPER[[3, 0, 5, 1, 4, 2]]
    sorted_adj = adjust_pvalues(P_PAPER, "holm")
    shuffled_adj = adjust_pvalues(shuffled, "holm")
    np.testing.assert_allclose(shuffled_adj, sorted_adj[[3, 0, 5, 1, 4, 2]])


def test_ordering_bonferroni_toughest():
    """p_Bonf >= p_Holm for every strategy (HL, footnote 14). BHY is not
    dominated per-value (it controls FDR, not FWER) so no such bound holds."""
    bonf = adjust_pvalues(P_PAPER, "bonferroni")
    holm = adjust_pvalues(P_PAPER, "holm")
    assert np.all(bonf >= holm - 1e-12)


def test_capped_at_one():
    got = adjust_pvalues(np.array([0.5, 0.9, 0.99]), "bonferroni")
    assert np.all(got <= 1.0)


def test_sharpe_pvalue_roundtrip():
    """t = SR*sqrt(T): SR of 2/sqrt(252) daily over 5y gives t ~ 2 -> p ~ 0.045."""
    sr = 2.0 / np.sqrt(252)
    p = sharpe_pvalue(sr, 252 * 5)
    assert 0.0 < p < 0.05


def test_haircut_reduces_sharpe():
    rng = np.random.default_rng(11)
    srs = rng.normal(0.02, 0.05, size=20)
    cand = int(np.argmax(srs))
    pvals = np.array([sharpe_pvalue(s, 1000) for s in srs])
    res = haircut_sharpe(srs[cand], 1000, pvals, cand)
    for method in ("bonferroni", "holm", "bhy"):
        assert res[method].haircut_sr <= srs[cand] + 1e-12
        assert 0.0 <= res[method].haircut_pct <= 1.0
    # Bonferroni is the toughest FWER method: smallest haircut SR
    assert res["bonferroni"].haircut_sr <= res["holm"].haircut_sr + 1e-12
