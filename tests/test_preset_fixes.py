"""Preset fixes in 1.4.5: control and reference recognition, row pairing,
reference bands of 0, the labeled-rows check and ELISA values outside the
standards."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from xstars.application import SelectionPayload
from xstars.config import ExperimentPreset, PrismConfig
from xstars.presets.elisa import ELISAOptions, ELISAPreset
from xstars.presets.qpcr import QPCROptions, QPCRPreset
from xstars.presets.reference import find_reference, is_reference_name
from xstars.presets.wb import WBOptions, WBPreset
from xstars.tools.standard_curve import (
    back_calculate,
    back_calculate_frame,
    fit_standard_curve,
    range_marks,
)

_analysis = import_module("xstars.application.analysis")


# ── Default control ──────────────────────────────────────────────────────

@pytest.mark.parametrize("groups, expected", [
    (["Drug A", "Drug B", "DMSO"], "DMSO"),
    (["siGene1", "siGene2", "siNC"], "siNC"),
    (["处理组", "对照组"], "对照组"),
    (["Blank", "Vehicle", "Drug"], "Vehicle"),
    (["Blank", "Low", "High"], "Low"),  # no control name: first non-blank
    (["Low", "High"], "Low"),
])
def test_preset_control_uses_the_control_names(groups, expected):
    assert _analysis.guess_control(groups) == expected


# ── Target / reference rows paired by position ───────────────────────────

def test_wb_missing_cells_leave_only_their_own_pair_out():
    # Control: target 1 missing in row 2, reference 3 missing in row 6.
    df = pd.DataFrame({
        "Control": [1.0, np.nan, 1.1, 2.0, 2.0, np.nan],
        "Drug": [2.0, 2.2, 2.1, 2.0, 2.0, 2.0],
    })
    out = WBPreset().transform(df, WBOptions(control_group="Control", has_reference=True))
    # Only the first Control pair is complete: 1.0 / 2.0.
    assert out["Control"].tolist()[0] == pytest.approx(1.0)
    assert out["Control"].isna().tolist() == [False, True, True]
    assert out["Drug"].tolist() == pytest.approx([2.0, 2.2, 2.1])


def test_missing_last_reference_in_a_shorter_column():
    df = pd.DataFrame({
        "Control": [1.0, 1.0, 1.0, 2.0, 2.0, np.nan, np.nan, np.nan],
        "Drug": [3.0, 3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0],
    })
    out = WBPreset().transform(df, WBOptions(control_group="Control", has_reference=True))
    assert out["Control"].isna().tolist() == [False, False, True, True]
    assert out["Drug"].tolist() == pytest.approx([3.0] * 4)


def test_qpcr_raw_ct_pairs_by_position():
    df = pd.DataFrame({
        "Control": [25.0, np.nan, 25.0, 20.0, 20.0, np.nan],
        "Treated": [24.0, 24.0, 24.0, 20.0, 20.0, 20.0],
    })
    out = QPCRPreset().transform(df, QPCROptions(control_group="Control",
                                                 input_format="raw_ct"))
    assert out["Control"].isna().tolist() == [False, True, True]
    assert out["Treated"].tolist() == pytest.approx([2.0, 2.0, 2.0])


# ── Reference band of 0 ──────────────────────────────────────────────────

def test_wb_zero_reference_stops_with_its_place():
    df = pd.DataFrame({"Control": [1.0, 1.0, 2.0, 2.0], "Drug": [1.0, 1.0, 0.0, 2.0]})
    with pytest.raises(ValueError, match=r"greater than 0.*reference 1 in 'Drug' is 0"):
        WBPreset().transform(df, WBOptions(control_group="Control", has_reference=True))


def test_wb_labeled_zero_reference_stops():
    labels = pd.Series(["p-AKT"] * 2 + ["GAPDH"] * 2)
    df = pd.DataFrame({"Control": [1.0, 1.0, 2.0, 2.0], "Drug": [1.0, 1.0, 2.0, 0.0]})
    with pytest.raises(ValueError, match=r"reference 2 in 'Drug' \(GAPDH\) is 0"):
        WBPreset().transform_labeled(labels, df, WBOptions(control_group="Control"))


# ── Reference among the row labels ───────────────────────────────────────

@pytest.mark.parametrize("name", [
    "GAPDH", "Gapdh", "β-actin", "beta actin", "ACTB", "α-Tubulin", "Vinculin",
    "GAPDH (37 kDa)", "18S rRNA", "U6", "Rplp0", "36B4", "Histone H3",
])
def test_reference_names(name):
    assert is_reference_name(name)


@pytest.mark.parametrize("name", ["p-AKT", "AKT", "H3K27me3", "PCNA", "Gene-A"])
def test_target_names_are_not_references(name):
    assert not is_reference_name(name)


def test_reference_is_found_wherever_it_is_listed():
    assert find_reference(["GAPDH", "p-AKT", "AKT"]) == "GAPDH"
    assert find_reference(["Target-A", "Target-B"]) == "Target-B"  # old rule


def test_labeled_wb_with_the_reference_listed_first():
    labels = pd.Series(["GAPDH"] * 3 + ["p-AKT"] * 3)
    df = pd.DataFrame({"Control": [2.0, 2.0, 2.0, 1.0, 1.1, 0.9],
                       "Drug": [2.0, 2.0, 2.0, 2.0, 2.2, 1.8]})
    results = WBPreset().transform_labeled(labels, df, WBOptions(control_group="Control"))
    assert [name for name, _ in results] == ["p-AKT"]
    assert results[0][1]["Drug"].mean() == pytest.approx(2.0)


def test_chosen_reference_wins():
    labels = pd.Series(["GAPDH"] * 3 + ["AKT"] * 3 + ["p-AKT"] * 3)
    df = pd.DataFrame({"Control": [1.0] * 9, "Drug": [1.0] * 9})
    results = WBPreset().transform_labeled(
        labels, df, WBOptions(control_group="Control", reference_protein="AKT")
    )
    assert [name for name, _ in results] == ["GAPDH", "p-AKT"]


# ── qPCR "Has reference gene" without row labels ─────────────────────────

RAW_CT = pd.DataFrame({
    "Control": [25.0, 25.2, 24.9, 18.0, 18.1, 17.9],
    "Treated": [23.0, 23.1, 22.9, 18.0, 18.2, 17.8],
})


def test_qpcr_reference_box_without_labels_reads_raw_ct():
    ticked = PrismConfig(experiment_preset=ExperimentPreset.QPCR,
                         preset_control_group="Control", preset_has_reference=True)
    raw = PrismConfig(experiment_preset=ExperimentPreset.QPCR,
                      preset_control_group="Control", preset_input_format="raw_ct")
    a = _analysis.analyze_dataframe(RAW_CT, ticked).transformed_data
    b = _analysis.analyze_dataframe(RAW_CT, raw).transformed_data
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 3


# ── Labeled rows go to the per-target analysis ───────────────────────────

def _labels(*names):
    return pd.Series(list(names))


def test_labeled_qpcr_uses_the_per_gene_analysis():
    config = PrismConfig(experiment_preset=ExperimentPreset.QPCR, preset_has_reference=True)
    assert _analysis.uses_labeled_rows(_labels("Gene-A", "GAPDH"), config)


def test_reference_labels_with_the_box_unticked_stop():
    config = PrismConfig(experiment_preset=ExperimentPreset.WB)
    with pytest.raises(ValueError, match='Tick "Has reference protein"'):
        _analysis.uses_labeled_rows(_labels("p-AKT", "p-AKT", "GAPDH"), config)


def test_sample_names_without_a_reference_are_dropped_as_before():
    config = PrismConfig(experiment_preset=ExperimentPreset.WB)
    assert not _analysis.uses_labeled_rows(_labels("Blot 1", "Blot 2"), config)
    assert not _analysis.uses_labeled_rows(None, config)
    none = PrismConfig(experiment_preset=ExperimentPreset.NONE, preset_has_reference=True)
    assert not _analysis.uses_labeled_rows(_labels("Gene-A", "GAPDH"), none)


def test_labeled_status_names_the_reference():
    payload = SelectionPayload(
        values=[["Gene", "Control", "Treated"],
                ["GAPDH", 18.0, 18.1], ["GAPDH", 18.1, 18.0], ["GAPDH", 17.9, 18.2],
                ["Il6", 25.0, 23.0], ["Il6", 25.2, 23.1], ["Il6", 24.9, 22.9]],
        address="A1:C7", sheet="qPCR",
    )
    config = PrismConfig(experiment_preset=ExperimentPreset.QPCR,
                         preset_control_group="Control", preset_has_reference=True)
    result = _analysis.analyze_selection(payload, config, output_start_cell="A10")
    assert [target.name for target in result.target_results] == ["Il6"]
    assert "reference GAPDH" in result.writeback_plan.status_message


def test_run_analysis_sends_labeled_qpcr_to_the_per_gene_analysis():
    pytest.importorskip("xlwings")
    main = import_module("xstars.main")
    labels = _labels("Gene-A", "Gene-A", "Gene-A", "GAPDH", "GAPDH", "GAPDH")
    config = PrismConfig(experiment_preset=ExperimentPreset.QPCR,
                         preset_control_group="Control", preset_has_reference=True)
    chosen = (config, mock.Mock(), labels, RAW_CT, mock.Mock(), mock.Mock())
    with mock.patch.object(main, "_analysis_settings", return_value=chosen), \
            mock.patch.object(main, "_run_qpcr_labeled") as per_gene, \
            mock.patch.object(main._application_analysis, "analyze_dataframe") as plain:
        main._run_impl(mock.Mock())
    per_gene.assert_called_once()
    plain.assert_not_called()


# ── ELISA: only values inside the standards ──────────────────────────────

def _elisa_fit():
    conc = np.repeat([0, 15.625, 31.25, 62.5, 125, 250, 500, 1000], 2).astype(float)
    rng = np.random.default_rng(1)
    od = 0.05 + 2.75 / (1 + (np.where(conc == 0, 1e-9, conc) / 300.0) ** -1.2)
    return fit_standard_curve(conc, od + rng.normal(0, 0.02, conc.size), "four_pl")


def test_no_extrapolation_above_the_top_standard():
    fit = _elisa_fit()
    od = np.array([0.5, 2.5, 2.79])
    values = back_calculate(fit, od)
    assert 15.625 < values[0] < 1000
    assert np.isnan(values[1:]).all()  # 1.4.0 reported up to 10× the top standard
    assert range_marks(fit, od).tolist() == ["", ">", ">"]


def test_od_beyond_the_plateaus_is_marked_by_side():
    fit = _elisa_fit()
    od = np.array([0.0, 3.5, np.nan])
    assert range_marks(fit, od).tolist() == ["<", ">", ""]


def test_decreasing_curve_marks_by_concentration():
    conc = np.array([0, 25, 50, 75, 100], dtype=float)
    fit = fit_standard_curve(conc, 2.0 - 0.015 * conc, "linear")
    assert range_marks(fit, np.array([2.5, 1.0, 0.1])).tolist() == ["<", "", ">"]


def test_back_calculated_table_shows_the_limits():
    fit = _elisa_fit()
    samples = pd.DataFrame({"A": [0.0, 0.5, 2.79], "B": [0.6, 0.7, np.nan]})
    calculation = back_calculate_frame(fit, samples)
    assert calculation.shown["A"].tolist()[0] == "<0"
    assert calculation.shown["A"].tolist()[2] == ">1000"
    assert np.isnan(calculation.values["A"].tolist()[2])
    assert (calculation.below, calculation.above) == (1, 1)
    assert calculation.range_rows() == [["Standard range", "0 – 1000"],
                                        ["Outside the range", "1 below, 1 above"]]
    assert calculation.note() == (
        "2 value(s) outside the standards (1 below 0, 1 above 1000) "
        "left out of the statistics"
    )


def test_elisa_preset_keeps_the_marks():
    preset = ELISAPreset()
    out = preset.transform(pd.DataFrame({"A": [0.5, 2.79, 0.6]}),
                           ELISAOptions(fit_result=_elisa_fit()))
    assert out["A"].isna().tolist() == [False, True, False]
    assert preset.last_result.back_calculation.above == 1


def _standards() -> SelectionPayload:
    fit_conc = [0, 15.625, 31.25, 62.5, 125, 250, 500, 1000]
    od = [0.05 + 2.75 / (1 + (max(c, 1e-9) / 300.0) ** -1.2) for c in fit_conc]
    return SelectionPayload(values=[[str(c) for c in fit_conc], od, od],
                            address="A1:H3", sheet="Std")


def _samples(rows) -> SelectionPayload:
    return SelectionPayload(values=[["Control", "Treated"], *rows],
                            address="A10:B14", sheet="Std")


def test_wps_elisa_writes_marks_and_says_how_many():
    rows = [[0.3, 1.0], [0.32, 1.1], [0.31, 2.79], [0.33, 1.05]]
    result = _analysis.elisa_selections(_standards(), _samples(rows), PrismConfig(),
                                        output_start_cell="A20")
    tables = [table.values for table in result.writeback_plan.tables]
    assert ["Standard range", "0 – 1000"] in tables[0]
    processed = next(t for t in tables if t[0] == ["Control", "Treated"])
    # Concentrations come before the statistics.
    assert tables.index(processed) < tables.index(next(t for t in tables if t[0][0] == "Group A"))
    assert processed[3][1] == ">1000"
    assert "1 value(s) outside the standards" in result.writeback_plan.status_message


def test_too_few_values_left_says_why():
    rows = [[0.3, 2.79], [0.32, 2.79], [0.31, 2.79], [0.33, 1.0]]
    with pytest.raises(ValueError, match="outside the standards"):
        _analysis.elisa_selections(_standards(), _samples(rows), PrismConfig(),
                                   output_start_cell="A20")


def test_wps_standard_curve_marks_without_mentioning_statistics():
    rows = [[0.3, 1.0], [0.32, 2.79], [0.31, 1.1], [0.33, 1.05]]
    result = _analysis.standard_curve_selection(
        _standards(), PrismConfig(), output_start_cell="A20", sample_payload=_samples(rows),
    )
    status = result.writeback_plan.status_message
    assert status.endswith("| 1 value(s) outside the standards (1 above 1000)")
    assert any(">1000" in map(str, row) for table in result.writeback_plan.tables
               for row in table.values)


def test_roundoff_at_the_lowest_and_highest_standard_is_inside():
    """Python 3.12 inverts the lowest standard's OD to 0.9999999999999998."""
    conc = np.array([1, 2, 3, 4, 5], dtype=float)
    fit = fit_standard_curve(conc, 0.5 * conc + 0.1, method="linear")
    off = replace(fit, inverse=lambda od: np.array([1 - 2e-16, 5 + 8e-16, 0.999, 5.01]))
    calculation = back_calculate_frame(off, pd.DataFrame({"A": [0.6, 2.6, 0.5995, 2.605]}))
    assert calculation.shown["A"].tolist()[:2] == [1.0, 5.0]
    assert calculation.shown["A"].tolist()[2:] == ["<1", ">5"]
    np.testing.assert_allclose(back_calculate(off, np.zeros(4))[:2], [1.0, 5.0])
