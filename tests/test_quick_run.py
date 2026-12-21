"""Quick Run repeats the last analysis from the settings window (1.4.5)."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from xstars.application.contracts import SCHEMA_VERSION
from xstars.config import (
    BaseTheme,
    ComparisonMode,
    ExperimentPreset,
    LookVersion,
    PalettePreset,
    PostHoc,
    PrismConfig,
    QPCRErrorSpace,
    StatsMethod,
    ViabilityReadout,
)
from xstars.last_run import (
    clear_last_run,
    load_last_run,
    quick_run_config,
    quick_status,
    save_last_run,
)

_analysis = import_module("xstars.application.analysis")
_worker = import_module("xstars.application.worker")

PLATE = pd.DataFrame({
    "Blank": [0.10, 0.11, 0.09],
    "DMSO": [1.10, 1.05, 1.15],
    "Drug 1uM": [0.80, 0.85, 0.78],
    "Drug 10uM": [0.40, 0.42, 0.38],
})


def _cck8_run() -> PrismConfig:
    return PrismConfig(
        experiment_preset=ExperimentPreset.CCK8,
        preset_control_group="DMSO",
        preset_blank_group="Blank",
        preset_readout=ViabilityReadout.INHIBITION,
        control_group="DMSO",
        hidden_comparisons=[["Drug 1uM", "Drug 10uM"]],
    )


@pytest.fixture
def settings_path(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setattr("xstars.config.DEFAULT_SETTINGS_PATH", path)
    return path


def test_record_keeps_every_preset_setting(settings_path):
    exported = replace(_cck8_run(), export_path="plate1.png")
    save_last_run(exported, list(PLATE.columns), labeled=False)
    last = load_last_run()
    assert last is not None
    config = last.config
    assert config.experiment_preset is ExperimentPreset.CCK8
    assert (config.preset_control_group, config.preset_blank_group) == ("DMSO", "Blank")
    assert config.preset_readout is ViabilityReadout.INHIBITION
    assert config.control_group == "DMSO"
    assert config.hidden_comparisons == [["Drug 1uM", "Drug 10uM"]]
    assert config.export_path == ""  # a file export is not repeated
    assert last.groups == list(PLATE.columns) and last.labeled is False


def test_quick_run_repeats_the_plate_exactly(settings_path):
    first = _cck8_run()
    expected = _analysis.analyze_dataframe(PLATE, first).transformed_data
    save_last_run(first, list(PLATE.columns), labeled=False)

    config, summary = quick_run_config(list(PLATE.columns), None)
    repeated = _analysis.analyze_dataframe(PLATE, config).transformed_data
    pd.testing.assert_frame_equal(repeated, expected)
    assert "Blank" not in repeated.columns
    assert repeated["DMSO"].mean() == pytest.approx(0.0, abs=1e-9)
    assert summary == (
        "Viability / inhibition, control DMSO, blank Blank, inhibition, "
        "compared with DMSO"
    )


def test_qpcr_raw_ct_and_error_space_are_repeated(settings_path):
    first = PrismConfig(experiment_preset=ExperimentPreset.QPCR,
                        preset_control_group="Control", preset_input_format="raw_ct",
                        preset_qpcr_error_space=QPCRErrorSpace.LINEAR)
    save_last_run(first, ["Control", "Treated"], labeled=False)
    config, summary = quick_run_config(["Control", "Treated"], None)
    assert config.preset_input_format == "raw_ct"
    assert config.preset_qpcr_error_space is QPCRErrorSpace.LINEAR
    assert summary == "qPCR, control Control, raw Ct"


def test_without_a_record_quick_run_uses_no_preset(settings_path):
    PrismConfig(experiment_preset=ExperimentPreset.CCK8,
                base_theme=BaseTheme.BW).save(settings_path)
    config, summary = quick_run_config(["Vehicle", "Drug"], None)
    assert config.experiment_preset is ExperimentPreset.NONE
    assert config.base_theme is BaseTheme.BW
    assert summary == ""


def test_missing_group_stops_with_what_is_repeated(settings_path):
    save_last_run(_cck8_run(), list(PLATE.columns), labeled=False)
    with pytest.raises(ValueError, match=r"Quick Run repeats the last analysis "
                       r"\(Viability.*\)\. This selection has no group 'Blank'"):
        quick_run_config(["DMSO", "Drug 1uM"], None)


def test_other_group_names_still_run(settings_path):
    save_last_run(_cck8_run(), list(PLATE.columns), labeled=False)
    config, _ = quick_run_config(["Blank", "DMSO", "Drug 5uM", "Drug 50uM"], None)
    assert config.preset_blank_group == "Blank"


def test_labeled_and_unlabeled_layouts_are_not_mixed(settings_path):
    wb = PrismConfig(experiment_preset=ExperimentPreset.WB, preset_control_group="Control",
                     preset_has_reference=True, preset_reference_protein="GAPDH")
    save_last_run(wb, ["Control", "Drug"], labeled=True)
    with pytest.raises(ValueError, match="had protein or gene names"):
        quick_run_config(["Control", "Drug"], None)
    with pytest.raises(ValueError, match="no rows named 'GAPDH'"):
        quick_run_config(["Control", "Drug"], pd.Series(["p-AKT", "Actin"]))
    config, _ = quick_run_config(["Control", "Drug"], pd.Series(["p-AKT", "GAPDH"]))
    assert config.preset_reference_protein == "GAPDH"

    save_last_run(wb, ["Control", "Drug"], labeled=False)
    with pytest.raises(ValueError, match="target rows above reference rows"):
        quick_run_config(["Control", "Drug"], pd.Series(["p-AKT", "GAPDH"]))


def test_theme_picked_on_the_ribbon_afterwards_applies(settings_path):
    save_last_run(_cck8_run(), list(PLATE.columns), labeled=False)
    ribbon = PrismConfig.load()
    ribbon.palette_preset = PalettePreset.PASTEL
    ribbon.save()
    config, _ = quick_run_config(list(PLATE.columns), None)
    assert config.palette_preset is PalettePreset.PASTEL
    assert config.experiment_preset is ExperimentPreset.CCK8


def test_elisa_is_not_recorded(settings_path):
    save_last_run(_cck8_run(), list(PLATE.columns), labeled=False)
    save_last_run(PrismConfig(experiment_preset=ExperimentPreset.ELISA), ["A"], False)
    assert load_last_run().config.experiment_preset is ExperimentPreset.CCK8


def test_new_figures_get_the_current_look(last_run_path, settings_path):
    save_last_run(replace(_cck8_run(), look_version=LookVersion.V1_5), list(PLATE.columns), labeled=False)
    assert "look_version" not in last_run_path.read_text(encoding="utf-8")
    config, _ = quick_run_config(list(PLATE.columns), None)
    assert config.look_version is PrismConfig().look_version


def test_unreadable_record_is_ignored(last_run_path, settings_path):
    last_run_path.write_text("{not json", encoding="utf-8")
    assert load_last_run() is None
    clear_last_run()
    assert not last_run_path.exists()


def test_quick_run_repeats_the_test_choice(settings_path):
    chosen = replace(
        _cck8_run(), paired=True, stats_method=StatsMethod.NONPARAMETRIC,
        posthoc=PostHoc.DUNN, comparisons=ComparisonMode.VS_CONTROL,
    )
    chosen.save()  # the settings file does not keep the test choice ...
    assert PrismConfig.load().stats_method is StatsMethod.AUTO
    save_last_run(chosen, list(PLATE.columns), labeled=False)
    config, _ = quick_run_config(list(PLATE.columns), None)
    # ... but Quick Run repeats it with the rest of the analysis.
    assert config.paired is True
    assert config.stats_method is StatsMethod.NONPARAMETRIC
    assert config.posthoc is PostHoc.DUNN
    assert config.comparisons is ComparisonMode.VS_CONTROL

def test_status_says_what_was_repeated():
    assert quick_status("XSTARS: Auto", "qPCR") == "XSTARS Quick Run (qPCR): Auto"
    assert quick_status("XSTARS: Auto", "") == "XSTARS: Auto"


# ── Hosts ────────────────────────────────────────────────────────────────

def test_excel_quick_run_repeats_the_last_analysis(settings_path):
    pytest.importorskip("xlwings")
    main = import_module("xstars.main")
    save_last_run(_cck8_run(), list(PLATE.columns), labeled=False)
    seen = {}

    def analyze(frame, config):
        seen["config"] = config
        raise RuntimeError("stop after the settings are chosen")

    with mock.patch.object(main, "_read_valid_selection", return_value=mock.Mock()), \
            mock.patch.object(main, "_read_selection_auto", return_value=(None, PLATE)), \
            mock.patch.object(main._application_analysis, "analyze_dataframe", analyze):
        with pytest.raises(RuntimeError):
            main._run_quick_impl(mock.Mock())
    assert seen["config"].preset_blank_group == "Blank"
    assert seen["config"].preset_readout is ViabilityReadout.INHIBITION


def test_excel_quick_run_status_says_what_was_repeated(settings_path):
    pytest.importorskip("xlwings")
    main = import_module("xstars.main")
    save_last_run(_cck8_run(), list(PLATE.columns), labeled=False)
    seen = {}

    def execute(book, sheet, result):
        seen["status"] = result.writeback_plan.status_message
        return []

    with mock.patch.object(main, "_read_valid_selection", return_value=mock.Mock(column=1)), \
            mock.patch.object(main, "_read_selection_auto", return_value=(None, PLATE)), \
            mock.patch.object(main, "_selection_output_row", return_value=10), \
            mock.patch.object(main, "_next_plot_name", return_value="XSTARS_Plot_1"), \
            mock.patch.object(main, "_execute_analysis_writeback", execute), \
            mock.patch.object(main, "_register_writeback_artifacts"):
        main._run_quick_impl(mock.Mock())
    assert seen["status"].startswith("XSTARS Quick Run (Viability / inhibition, control DMSO")

def _quick_request(directory: Path) -> dict:
    values = [list(PLATE.columns)] + PLATE.values.tolist()
    return {
        "version": SCHEMA_VERSION,
        "command": "run_quick",
        "selection": {"version": SCHEMA_VERSION, "values": values,
                      "address": "$A$1:$D$4", "sheet": "Plate"},
        "config": {"output_stats": True, "output_data": False},
        "cancelPath": str((directory / "cancel").resolve()),
    }


def test_wps_quick_run_repeats_the_last_analysis(tmp_path, settings_path):
    save_last_run(_cck8_run(), list(PLATE.columns), labeled=False)
    output = _worker.execute_request(_quick_request(tmp_path), tmp_path)
    assert output["ok"] is True
    status = output["writebackPlan"]["statusMessage"]
    assert status.startswith("XSTARS Quick Run (Viability / inhibition, control DMSO")


def _numbered_targets() -> list[list]:
    """Targets 1-3 (3 the loading control), three lanes each, as a sheet gives them."""
    import numpy as np

    rng = np.random.default_rng(8)
    rows: list[list] = [["Target", "Ctrl", "Drug A", "Drug B"]]
    for target, means in ((1.0, [1000, 1800, 2600]), (2.0, [800, 820, 1500]),
                          (3.0, [3000, 3100, 2900])):
        for _ in range(3):
            rows.append([target] + [float(rng.normal(m, m * 0.08)) for m in means])
    return rows


def _grouped_wb_run() -> PrismConfig:
    return PrismConfig(
        experiment_preset=ExperimentPreset.WB, preset_control_group="Ctrl",
        preset_has_reference=True, preset_reference_protein="3", grouped_chart=True,
    )


def test_wps_quick_run_repeats_a_grouped_chart_with_numbered_clusters(tmp_path, settings_path):
    # Saved as the settings window saves it: the number column is no group.
    save_last_run(_grouped_wb_run(), ["Ctrl", "Drug A", "Drug B"], labeled=True)
    request = _quick_request(tmp_path)
    request["selection"].update(values=_numbered_targets(), address="$A$1:$D$10")
    output = _worker.execute_request(request, tmp_path)
    assert output["ok"] is True, output
    assert "grouped chart" in output["writebackPlan"]["statusMessage"]


def test_excel_quick_run_repeats_a_grouped_chart_with_numbered_clusters(settings_path):
    pytest.importorskip("xlwings")
    main = import_module("xstars.main")
    save_last_run(_grouped_wb_run(), ["Ctrl", "Drug A", "Drug B"], labeled=True)
    rows = _numbered_targets()
    frame = pd.DataFrame(rows[1:], columns=rows[0])
    seen = {}

    def grouped(book, sheet, handler, labels, df_wide, config, quick=""):
        seen.update(labels=list(labels), groups=list(df_wide.columns), quick=quick)

    with mock.patch.object(main, "_read_valid_selection", return_value=mock.Mock()), \
            mock.patch.object(main, "_read_selection_auto", return_value=(None, frame)), \
            mock.patch.object(main, "_run_grouped", grouped):
        main._run_quick_impl(mock.Mock())
    assert seen["labels"] == ["1"] * 3 + ["2"] * 3 + ["3"] * 3
    assert seen["groups"] == ["Ctrl", "Drug A", "Drug B"] and "grouped chart" in seen["quick"]


def test_reset_settings_forgets_the_last_analysis(last_run_path, settings_path):
    save_last_run(_cck8_run(), list(PLATE.columns), labeled=False)
    _worker._execute_setting(_worker.Command.RESET_SETTINGS, PrismConfig())
    assert not last_run_path.exists()
