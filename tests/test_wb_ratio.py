"""Western blots with one membrane (experiment) per row are tested as log ratios (1.8)."""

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
MEMBRANES = PrismConfig(experiment_preset=ExperimentPreset.WB, preset_wb_membranes=True)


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
    result = StatsEngine(MEMBRANES).analyze(fold[["Con", "A"]])
    expected = stats.ttest_rel(np.log(RATIOS["Con"]), np.log(RATIOS["A"]))
    assert result.method == "Ratio paired t-test" and result.log_ratios
    assert result.pairs[0].p_value == pytest.approx(expected.pvalue, rel=1e-12)
    assert "log ratios" in result.decision_path
    assert ["Scale", "Log of the ratios, matched by row (each row one membrane)"] in result.summary


@pytest.mark.parametrize("normalize", list(WBNormalize))
def test_p_values_do_not_depend_on_what_each_row_is_divided_by(normalize):
    """Each row's control, or the mean of the controls: the same tests."""
    rows = labeled_rows(RATIOS)
    result = api.analyze(rows, "wb", preset_wb_membranes=True, preset_wb_normalize=normalize, plot=False)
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


def test_paired_means_the_same_for_wb_as_for_any_data():
    """WB + Paired: a plain paired test on fold change over the control mean, as in 1.7."""
    rows = labeled_rows(RATIOS[["Con", "A"]])
    result = api.analyze(rows, "wb", paired=True, plot=False).analyses[0]
    fold = RATIOS[["Con", "A"]] / RATIOS["Con"].mean()
    np.testing.assert_allclose(result.data["A"], fold["A"])
    assert result.stats.method == "Paired t-test" and not result.stats.log_ratios
    assert result.stats.pairs[0].p_value == pytest.approx(
        stats.ttest_rel(fold["Con"], fold["A"]).pvalue, rel=1e-10)
    unpaired = api.analyze(rows, "wb", plot=False).analyses[0].stats
    assert unpaired.method == "Unpaired t-test" and not unpaired.log_ratios


def test_membranes_are_a_wb_design_only():
    plain = api.analyze([list(RATIOS.columns), *RATIOS.values.tolist()],
                        preset_wb_membranes=True, plot=False)
    assert not plain.stats.log_ratios and plain.stats.paired_rows is None


def test_paired_does_not_change_the_membrane_test():
    """Both set (the window never does): the membrane design decides the test."""
    rows = labeled_rows(RATIOS)
    alone = api.analyze(rows, "wb", preset_wb_membranes=True, plot=False).analyses[0].stats
    both = api.analyze(rows, "wb", preset_wb_membranes=True, paired=True, plot=False)
    both = both.analyses[0].stats
    assert both.method == alone.method
    assert [p.p_value for p in both.pairs] == [p.p_value for p in alone.pairs]


def test_the_result_names_the_design():
    result = api.analyze(labeled_rows(RATIOS), "wb", preset_wb_membranes=True, plot=False)
    analysis = result.analyses[0]
    assert "one membrane per row, log ratios" in analysis.stats.decision_path
    assert ["Membranes", "4 used"] in analysis.stats.summary
    assert analysis.provenance["wb_membranes"] is True and analysis.provenance["paired"] is True


def test_two_way_anova_refuses_membranes():
    rows = labeled_rows(RATIOS) + [["AKT", *r] for r in RATIOS.to_numpy().tolist()]
    rows = [rows[0], *rows[9:], *rows[1:9]]  # GAPDH last
    grouped = dict(preset_wb_membranes=True, grouped_chart=True, plot=False)
    each = api.analyze(rows, "wb", **grouped).analyses[0].stats
    assert "Repeated-measures ANOVA" in each.method
    with pytest.raises(ValueError, match="one membrane per row"):
        api.analyze(rows, "wb", grouped_stats="two_way", **grouped)


def test_a_value_of_zero_cannot_be_tested_as_a_ratio():
    zero = RATIOS.copy()
    zero.loc[1, "B"] = 0.0
    with pytest.raises(ValueError, match="B has a value of 0"):
        StatsEngine(MEMBRANES).analyze(zero)
    no_control = RATIOS.copy()
    no_control.loc[2, "Con"] = 0.0
    with pytest.raises(ValueError, match="row 3"):
        WBPreset().transform(no_control, WBOptions(control_group="Con", each_row=True))


def test_a_row_without_its_control_is_left_out():
    gap = RATIOS.copy()
    gap.loc[3, "Con"] = np.nan
    fold = WBPreset().transform(gap, WBOptions(control_group="Con", each_row=True))
    assert fold.loc[3].isna().all()
    result = StatsEngine(MEMBRANES).analyze(fold)
    assert result.paired_rows == 3 and result.excluded_rows == 1


def test_methods_text_names_the_ratio_test():
    result = api.analyze(labeled_rows(RATIOS[["Con", "A"]]), "wb", preset_wb_membranes=True, plot=False)
    text = methods_paragraph(result.analyses[0], reference="GAPDH")
    assert "relative to Con on the same membrane" in text
    assert "ratio paired t-test (a paired t-test on log-transformed ratios)" in text
    many = api.analyze(labeled_rows(RATIOS), "wb", preset_wb_membranes=True, plot=False)
    text = methods_paragraph(many.analyses[0], reference="GAPDH")
    assert "matched by membrane (each membrane one experiment)." in text
    assert "n = 4 membranes" in text


def test_a_grouped_chart_names_the_membrane_design():
    """Each protein is tested on its own; the record and methods text say how."""
    akt = [["AKT", *r] for r in RATIOS.to_numpy().tolist()]
    header, *body = labeled_rows(RATIOS)
    result = api.analyze([header, *akt, *body], "wb", preset_wb_membranes=True,
                         grouped_chart=True, plot=False)
    analysis = result.analyses[0]
    assert analysis.provenance["wb_membranes"] is True and analysis.provenance["paired"] is True
    assert "one membrane per row, log ratios" in analysis.stats.decision_path
    assert any(row[0] == "Scale" for row in analysis.stats.summary)
    text = methods_paragraph(analysis, reference="GAPDH")
    assert "n = 4 membranes" in text
    assert "matched by membrane (each membrane one experiment)." in text


def test_a_saved_figure_keeps_the_membrane_design():
    from xstars.artifacts import _stats_from_dict, _stats_to_dict

    stats_result = StatsEngine(MEMBRANES).analyze(RATIOS)
    assert _stats_from_dict(_stats_to_dict(stats_result)).log_ratios is True


def test_a_grouped_chart_counts_the_rows_left_out():
    akt = [["AKT", *r] for r in RATIOS.to_numpy().tolist()]
    header, *body = labeled_rows(RATIOS)
    akt[1][2] = body[2][3] = None  # one membrane incomplete for each protein
    result = api.analyze([header, *akt, *body], "wb", preset_wb_membranes=True,
                         grouped_chart=True, plot=False).analyses[0].stats
    assert (result.paired_rows, result.excluded_rows) == (3, 2)
