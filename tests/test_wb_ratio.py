"""Paired Western blots (each row one experiment) are tested as log ratios (1.8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from xstars import api
from xstars.config import ExperimentPreset, PrismConfig, WBNormalize
from xstars.methods_text import methods_paragraph
from xstars.presets.wb import WBOptions, WBPreset
from xstars.stats_engine import StatsEngine

# Target ÷ loading control per membrane: membrane 2 transferred twice as well
RATIOS = pd.DataFrame({
    "Con": [1.0, 2.0, 0.5, 1.4],
    "A": [1.8, 3.1, 1.2, 2.2],
    "B": [0.6, 1.5, 0.3, 0.9],
    "C": [2.0, 4.4, 1.1, 2.6],
})
WB_PAIRED = PrismConfig(experiment_preset=ExperimentPreset.WB, paired=True)


def labeled_rows(ratios: pd.DataFrame) -> list[list[object]]:
    """Target rows then GAPDH rows, target = ratio × GAPDH."""
    gapdh = np.array([[1000.0 + 37 * r + 11 * c for c in range(ratios.shape[1])]
                      for r in range(len(ratios))])
    target = ratios.to_numpy() * gapdh
    header = [["Label", *ratios.columns]]
    return (header + [["GPLD1", *row] for row in target.tolist()]
            + [["GAPDH", *row] for row in gapdh.tolist()])


def test_each_row_is_divided_by_its_own_control():
    fold = WBPreset().transform(RATIOS, WBOptions(control_group="Con", each_row=True))
    assert fold["Con"].tolist() == [1.0, 1.0, 1.0, 1.0]
    np.testing.assert_allclose(fold["A"], RATIOS["A"] / RATIOS["Con"])
    by_mean = WBPreset().transform(RATIOS, WBOptions(control_group="Con"))
    np.testing.assert_allclose(by_mean["A"], RATIOS["A"] / RATIOS["Con"].mean())


def test_two_groups_get_the_ratio_paired_t_test():
    fold = WBPreset().transform(RATIOS, WBOptions(control_group="Con", each_row=True))
    result = StatsEngine(WB_PAIRED).analyze(fold[["Con", "A"]])
    expected = stats.ttest_rel(np.log(RATIOS["Con"]), np.log(RATIOS["A"]))
    assert result.method == "Ratio paired t-test" and result.log_ratios
    assert result.pairs[0].p_value == pytest.approx(expected.pvalue, rel=1e-12)
    assert "log ratios" in result.decision_path
    assert ["Scale", "Log of the ratios, paired by row (each row one experiment)"] in result.summary


@pytest.mark.parametrize("normalize", list(WBNormalize))
def test_p_values_do_not_depend_on_what_each_row_is_divided_by(normalize):
    """Each row's control, or the mean of the controls: the same tests."""
    rows = labeled_rows(RATIOS)
    result = api.analyze(rows, "wb", paired=True, preset_wb_normalize=normalize, plot=False)
    analysis = result.analyses[0]
    logs = np.log(RATIOS.to_numpy())
    # repeated-measures ANOVA on the logs, as for any paired data without a preset
    plain = StatsEngine(PrismConfig(paired=True, control_group="Con")).analyze(
        pd.DataFrame(logs, columns=RATIOS.columns))
    assert analysis.stats.omnibus_p == pytest.approx(plain.omnibus_p, rel=1e-10)
    assert [p.p_value for p in analysis.stats.pairs] == pytest.approx(
        [p.p_value for p in plain.pairs], rel=1e-10)
    control = analysis.data["Con"]
    if normalize is WBNormalize.EACH_ROW:
        assert control.tolist() == pytest.approx([1.0] * 4)  # no error bar on the control
    else:
        assert control.std() > 0 and control.mean() == pytest.approx(1.0)


def test_unpaired_wb_and_older_figures_keep_their_tests():
    fold = WBPreset().transform(RATIOS, WBOptions(control_group="Con"))
    unpaired = StatsEngine(PrismConfig(experiment_preset=ExperimentPreset.WB)).analyze(
        fold[["Con", "A"]])
    assert unpaired.method == "Unpaired t-test" and not unpaired.log_ratios
    old = PrismConfig(experiment_preset=ExperimentPreset.WB, paired=True, analysis_version="1.6")
    result = StatsEngine(old).analyze(fold[["Con", "A"]])
    assert result.method == "Paired t-test" and not result.log_ratios
    assert result.pairs[0].p_value == pytest.approx(
        stats.ttest_rel(fold["Con"], fold["A"]).pvalue, rel=1e-12)
    # and a 1.6 figure divides by the control mean, paired or not
    rerun = api.analyze(labeled_rows(RATIOS), "wb", paired=True, analysis_version="1.6", plot=False)
    assert rerun.analyses[0].data["Con"].std() > 0


def test_a_value_of_zero_cannot_be_tested_as_a_ratio():
    zero = RATIOS.copy()
    zero.loc[1, "B"] = 0.0
    with pytest.raises(ValueError, match="B has a value of 0"):
        StatsEngine(WB_PAIRED).analyze(zero)
    no_control = RATIOS.copy()
    no_control.loc[2, "Con"] = 0.0
    with pytest.raises(ValueError, match="row 3"):
        WBPreset().transform(no_control, WBOptions(control_group="Con", each_row=True))


def test_a_row_without_its_control_is_left_out():
    gap = RATIOS.copy()
    gap.loc[3, "Con"] = np.nan
    fold = WBPreset().transform(gap, WBOptions(control_group="Con", each_row=True))
    assert fold.loc[3].isna().all()
    result = StatsEngine(WB_PAIRED).analyze(fold)
    assert result.paired_rows == 3 and result.excluded_rows == 1


def test_methods_text_names_the_ratio_test():
    result = api.analyze(labeled_rows(RATIOS[["Con", "A"]]), "wb", paired=True, plot=False)
    text = methods_paragraph(result.analyses[0], reference="GAPDH")
    assert "relative to Con of the same experiment" in text
    assert "ratio paired t-test (a paired t-test on log-transformed ratios)" in text
    many = api.analyze(labeled_rows(RATIOS), "wb", paired=True, plot=False)
    text = methods_paragraph(many.analyses[0], reference="GAPDH")
    assert "Tests were run on log-transformed ratios, paired by experiment." in text
