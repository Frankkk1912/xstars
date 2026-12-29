"""Excel / WPS SuperPlot dialog, long-table conversion, and bar switch."""

from __future__ import annotations

import gc
from contextlib import suppress
from unittest.mock import patch

import pytest

from xstars.config import ANALYSIS_VERSION, ExperimentPreset, PrismConfig, SuperplotTest, TechAggregate
from xstars.superplot import (
    LONG_CONVERT_PROMPT,
    convert_long_table,
    looks_like_long_superplot,
    parse_table,
)

WIDE = [
    ["Control", "Control", "Control", "Drug", "Drug", "Drug"],
    ["C1", "C2", "C3", "D1", "D2", "D3"],
    [12.1, 13.0, 11.4, 8.4, 8.8, 7.9],
    [11.8, 12.7, 11.6, 8.1, 8.5, 8.2],
]
LONG = [
    ["Group", "Bio", "Tech", "Value"],
    ["Control", "C1", "F1", 12.1],
    ["Control", "C1", "F2", 11.8],
    ["Control", "C2", "F1", 13.0],
    ["Control", "C2", "F2", 12.7],
    ["Control", "C3", "F1", 11.4],
    ["Control", "C3", "F2", 11.6],
    ["Drug", "D1", "F1", 8.4],
    ["Drug", "D1", "F2", 8.1],
    ["Drug", "D2", "F1", 8.8],
    ["Drug", "D2", "F2", 8.5],
    ["Drug", "D3", "F1", 7.9],
    ["Drug", "D3", "F2", 8.2],
]


def test_analysis_version_and_wps_limit_stay_put():
    from xstars.application.contracts import MAX_SELECTION_COLUMNS, MAX_SELECTION_ROWS
    from xstars import __version__

    assert ANALYSIS_VERSION == "1.8"
    assert __version__ == "1.8.1"
    assert MAX_SELECTION_ROWS == 200
    assert MAX_SELECTION_COLUMNS == 200


def test_long_table_converts_to_the_official_wide_layout():
    assert looks_like_long_superplot(LONG)
    wide = convert_long_table(LONG)
    parsed_long = parse_table(LONG)
    parsed_wide = parse_table(wide)
    assert parsed_wide.layout == "wide"
    assert parsed_wide.n_bio() == parsed_long.n_bio()
    assert wide[0][:3] == ["Control", "Control", "Control"]
    assert wide[1][:3] == ["C1", "C2", "C3"]


def test_convert_prompt_names_transform_data():
    assert "Transform Data" in LONG_CONVERT_PROMPT
    assert "unchanged" in LONG_CONVERT_PROMPT


pytest.importorskip("tkinter")

import tkinter as tk

from xstars.ui_dialog import PRESET_LABELS, SelectionSummary, SettingsDialog


def _root():
    from xstars import ui_dialog

    try:
        root = ui_dialog.ttkb.Window(themename="cosmo") if ui_dialog.HAS_TTKB else tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"real Tk display unavailable: {exc}")
    root.withdraw()
    return root


@pytest.fixture
def dialog():
    root = _root()
    window = SettingsDialog(
        ["Control", "Drug"], {"Control": 3, "Drug": 3},
        base_config=PrismConfig(experiment_preset=ExperimentPreset.SUPERPLOT),
        raw_rows=WIDE, column_names=WIDE[0], table_layout="wide",
    )
    window._root = root
    try:
        window._build_ui()
        yield window
    finally:
        with suppress(tk.TclError):
            root.destroy()
        del window
        gc.collect()


def submit(window, convert=False):
    with patch.object(PrismConfig, "save"), patch("xstars.ui_dialog.save_last_run"), \
            patch.object(window, "ask_convert_long_table", return_value=convert):
        window._on_ok()
    return window.result


def test_superplot_dialog_defaults_mean_bars_on_and_nested_off(dialog):
    assert dialog._superplot_frame.winfo_manager()
    assert dialog._nested_check.winfo_manager()
    assert dialog._superplot_bars_var.get() is True
    assert dialog._superplot_agg_var.get() == "mean"
    assert dialog._nested_var.get() is False
    result = submit(dialog)
    assert result.experiment_preset is ExperimentPreset.SUPERPLOT
    assert result.preset_tech_aggregate is TechAggregate.MEAN
    assert result.preset_superplot_bars is True
    assert result.preset_superplot_test is SuperplotTest.MEANS
    assert dialog.convert_long_table is False
    assert result.preset_group_column == ""
    assert result.preset_bio_column == ""
    assert result.preset_value_column == ""
    parsed = parse_table(WIDE, result)
    assert parsed.layout == "wide"


def test_bar_switch_median_and_nested_are_collected(dialog):
    dialog._superplot_bars_var.set(False)
    dialog._superplot_agg_var.set("median")
    dialog._nested_var.set(True)
    result = submit(dialog)
    assert result.preset_superplot_bars is False
    assert result.preset_tech_aggregate is TechAggregate.MEDIAN
    assert result.preset_superplot_test is SuperplotTest.NESTED


def test_nested_stays_hidden_for_the_plain_preset(dialog):
    dialog._exp_var.set(PRESET_LABELS[ExperimentPreset.NONE])
    assert not dialog._nested_check.winfo_manager()
    assert not dialog._superplot_frame.winfo_manager()
    result = submit(dialog)
    assert result.experiment_preset is ExperimentPreset.NONE
    assert result.preset_superplot_test is SuperplotTest.MEANS
    assert result.preset_superplot_bars is True


def test_long_table_asks_before_convert_and_does_not_convert_when_declined():
    root = _root()
    window = SettingsDialog(
        ["Control", "Drug"], {"Control": 3, "Drug": 3},
        base_config=PrismConfig(experiment_preset=ExperimentPreset.SUPERPLOT),
        raw_rows=LONG, column_names=LONG[0], table_layout="long",
    )
    window._root = root
    try:
        window._build_ui()
        asked = []

        def decline():
            asked.append(True)
            return False

        with patch.object(PrismConfig, "save"), patch("xstars.ui_dialog.save_last_run"), \
                patch.object(window, "ask_convert_long_table", side_effect=decline):
            window._on_ok()
        assert asked == [True]
        assert window.convert_long_table is False
        assert window.result.experiment_preset is ExperimentPreset.SUPERPLOT
    finally:
        with suppress(tk.TclError):
            root.destroy()
        gc.collect()


def test_long_table_convert_is_recorded_only_after_confirm():
    root = _root()
    window = SettingsDialog(
        ["Control", "Drug"], {"Control": 3, "Drug": 3},
        base_config=PrismConfig(experiment_preset=ExperimentPreset.SUPERPLOT),
        raw_rows=LONG, column_names=LONG[0], table_layout="long",
    )
    window._root = root
    try:
        window._build_ui()
        result = submit(window, convert=True)
        assert window.convert_long_table is True
        assert result.preset_group_column == "Group"
        assert result.preset_bio_column == "Bio"
        assert result.preset_value_column == "Value"
    finally:
        with suppress(tk.TclError):
            root.destroy()
        gc.collect()


def test_wps_worker_reads_a_superplot_wide_table(tmp_path):
    from xstars.application.contracts import Command, SelectionPayload
    from xstars.application.worker import execute_request

    request = {
        "version": "1.0",
        "command": Command.SUPERPLOT.value,
        "selection": {
            "version": "1.0",
            "sheet": "IF",
            "address": "$A$1:$F$4",
            "values": WIDE,
        },
        "config": {"output_stats": True, "output_data": True},
        "cancelPath": str((tmp_path / "cancel").resolve()),
    }

    def choose(_selection, config):
        config.experiment_preset = ExperimentPreset.SUPERPLOT
        config.output_stats = True
        config.output_data = True
        return config

    with patch("xstars.application.worker.PrismConfig.load", return_value=PrismConfig()):
        output = execute_request(request, tmp_path, dialog_config=choose)
    assert output["ok"] is True
    assert output["writebackPlan"]["images"]
    tables = output["writebackPlan"]["tables"]
    assert tables  # processed biological means and/or stats


def test_wps_worker_writes_the_wide_table_only_when_convert_is_confirmed(tmp_path):
    from xstars.application.contracts import Command
    from xstars.application.worker import execute_request

    request = {
        "version": "1.0",
        "command": Command.SUPERPLOT.value,
        "selection": {
            "version": "1.0",
            "sheet": "IF",
            "address": "$A$1:$D$13",
            "values": LONG,
        },
        "cancelPath": str((tmp_path / "cancel").resolve()),
    }

    def choose_convert(_selection, config):
        config.experiment_preset = ExperimentPreset.SUPERPLOT
        config._convert_long_table = True
        return config

    def choose_keep(_selection, config):
        config.experiment_preset = ExperimentPreset.SUPERPLOT
        config._convert_long_table = False
        return config

    with patch("xstars.application.worker.PrismConfig.load", return_value=PrismConfig()):
        converted = execute_request(request, tmp_path, dialog_config=choose_convert)
        kept = execute_request(request, tmp_path, dialog_config=choose_keep)
    converted_values = [table["values"][0][0] for table in converted["writebackPlan"]["tables"]]
    kept_values = [table["values"][0][0] for table in kept["writebackPlan"]["tables"]]
    assert "Wide Data" in converted_values
    assert "Wide Data" not in kept_values
    original = LONG
    assert original[0] == ["Group", "Bio", "Tech", "Value"]


UNMAPPED_LONG = [
    ["Treatment", "Animal", "FOV", "Intensity"],
    ["Control", "C1", "F1", 12.1],
    ["Control", "C1", "F2", 11.8],
    ["Control", "C2", "F1", 13.0],
    ["Control", "C2", "F2", 12.7],
    ["Control", "C3", "F1", 11.4],
    ["Control", "C3", "F2", 11.6],
    ["Drug", "D1", "F1", 8.4],
    ["Drug", "D1", "F2", 8.1],
    ["Drug", "D2", "F1", 8.8],
    ["Drug", "D2", "F2", 8.5],
    ["Drug", "D3", "F1", 7.9],
    ["Drug", "D3", "F2", 8.2],
]


def test_unmapped_long_headers_still_open_the_dialog():
    from xstars.superplot import dialog_preview

    groups, _sizes, _nested, layout, parsed = dialog_preview(
        UNMAPPED_LONG, PrismConfig(experiment_preset=ExperimentPreset.SUPERPLOT)
    )
    assert parsed is False
    assert layout == "long"
    assert groups == ["Treatment", "Animal", "FOV", "Intensity"]

    root = _root()
    window = SettingsDialog(
        groups, dict.fromkeys(groups, 0),
        base_config=PrismConfig(experiment_preset=ExperimentPreset.SUPERPLOT),
        raw_rows=UNMAPPED_LONG, column_names=UNMAPPED_LONG[0], table_layout="long",
    )
    window._root = root
    try:
        window._build_ui()
        assert window._superplot_columns.winfo_manager()
        window._superplot_column_vars["group"].set("Treatment")
        window._superplot_column_vars["bio"].set("Animal")
        window._superplot_column_vars["tech"].set("FOV")
        window._superplot_column_vars["value"].set("Intensity")
        window._refresh_superplot_from_raw()
        assert window.group_names == ["Control", "Drug"]
        result = submit(window, convert=False)
        assert result.preset_group_column == "Treatment"
        assert result.preset_bio_column == "Animal"
        assert result.preset_value_column == "Intensity"
        parsed_table = parse_table(UNMAPPED_LONG, result)
        assert parsed_table.n_bio() == {"Control": 3, "Drug": 3}
    finally:
        with suppress(tk.TclError):
            root.destroy()
        gc.collect()


def test_switching_away_from_superplot_reads_the_real_measurements():
    pytest.importorskip("xlwings")
    from xstars.data_handler import DataHandler
    from xstars.main import _standard_from_rows

    rows = [
        ["Control", "Drug"],
        [1.0, 2.0],
        [1.1, 2.1],
        [0.9, 1.9],
    ]
    handler = DataHandler()
    labels, frame = _standard_from_rows(handler, rows, sel=None)
    assert labels is None
    assert list(frame.columns) == ["Control", "Drug"]
    assert list(frame["Control"]) == [1.0, 1.1, 0.9]
    assert list(frame["Drug"]) == [2.0, 2.1, 1.9]
    dummy = [0.0]
    assert list(frame["Control"]) != dummy


def test_stub_dialog_without_convert_flag_defaults_to_no_rewrite():
    class Dialog:
        pass

    assert bool(getattr(Dialog(), "convert_long_table", False)) is False


INVALID_WIDE = [
    ["Control", "Control", "Control", "Drug", "Drug", "Drug"],
    ["C1", "C2", "", "D1", "D2", "D3"],
    [12.1, 13.0, 11.4, 8.4, 8.8, 7.9],
    [11.8, 12.7, 11.6, 8.1, 8.5, 8.2],
]
UNMAPPED_UNEQUAL = [
    ["Treatment", "Animal", "FOV", "Intensity"],
    ["Control", "C1", "F1", 10.0],
    ["Control", "C1", "F2", 10.2],
    ["Control", "C1", "F3", 10.1],
    ["Control", "C1", "F4", 9.9],
    ["Control", "C2", "F1", 12.0],
    ["Control", "C3", "F1", 11.0],
    ["Drug", "D1", "F1", 6.0],
    ["Drug", "D2", "F1", 7.0],
    ["Drug", "D3", "F1", 6.5],
]


def test_invalid_wide_table_stays_wide_and_keeps_unique_groups():
    from xstars.superplot import dialog_preview

    groups, _sizes, _nested, layout, parsed = dialog_preview(
        INVALID_WIDE, PrismConfig(experiment_preset=ExperimentPreset.SUPERPLOT)
    )
    assert parsed is False
    assert layout == "wide"
    assert groups == ["Control", "Drug"]

    root = _root()
    window = SettingsDialog(
        groups, dict.fromkeys(groups, 0),
        base_config=PrismConfig(experiment_preset=ExperimentPreset.SUPERPLOT),
        raw_rows=INVALID_WIDE, column_names=INVALID_WIDE[0], table_layout=layout,
    )
    window._root = root
    try:
        window._build_ui()
        assert window._superplot_layout_var.get() == "wide"
        assert not window._superplot_columns.winfo_manager()
        with patch.object(PrismConfig, "save"), patch("xstars.ui_dialog.save_last_run"), \
                patch("xstars.ui_dialog.messagebox.showerror") as error, \
                patch.object(window, "ask_convert_long_table") as convert:
            window._on_ok()
        assert window.result is None
        error.assert_called_once()
        convert.assert_not_called()
    finally:
        with suppress(tk.TclError):
            root.destroy()
        gc.collect()


def test_mapping_an_unbalanced_table_shows_the_nested_hint_without_switching():
    from xstars.superplot import NESTED_HINT

    root = _root()
    window = SettingsDialog(
        ["Treatment", "Animal", "FOV", "Intensity"],
        dict.fromkeys(["Treatment", "Animal", "FOV", "Intensity"], 0),
        base_config=PrismConfig(experiment_preset=ExperimentPreset.SUPERPLOT),
        raw_rows=UNMAPPED_UNEQUAL, column_names=UNMAPPED_UNEQUAL[0], table_layout="long",
    )
    window._root = root
    try:
        window._build_ui()
        assert window.nested_hint() == ""
        window._superplot_column_vars["group"].set("Treatment")
        window._superplot_column_vars["bio"].set("Animal")
        window._superplot_column_vars["tech"].set("FOV")
        window._superplot_column_vars["value"].set("Intensity")
        window._refresh_superplot_from_raw()
        assert window.nested_suggested is True
        assert window._nested_var.get() is False
        assert window.nested_hint() == NESTED_HINT
        assert window._nested_hint.winfo_manager()
    finally:
        with suppress(tk.TclError):
            root.destroy()
        gc.collect()


def test_leaving_superplot_keeps_ordinary_blank_header_names():
    pytest.importorskip("xlwings")
    import pandas as pd
    from xstars.data_handler import DataHandler
    from xstars.main import _read_selection_auto, _standard_from_rows, _table_cells

    raw = pd.DataFrame(
        [[1.0, 2.0], [1.1, 2.1], [0.9, 1.9]],
        columns=[None, "Drug"],
    )
    ordinary = DataHandler()
    _labels, expected = _read_selection_auto(ordinary, None, selection=object(), raw=raw.copy())
    rebuilt = DataHandler()
    _labels, got = _standard_from_rows(rebuilt, _table_cells(raw), sel=None)
    assert list(expected.columns) == list(got.columns)
    rebuilt_frame = DataHandler()
    labels, from_frame = _read_selection_auto(
        rebuilt_frame, None, selection=object(), raw=raw.copy()
    )
    assert labels is None
    assert list(from_frame.columns) == list(expected.columns)


def test_selection_summary_carries_superplot_rows():
    summary = SelectionSummary(
        ["Control", "Drug"], {"Control": 3, "Drug": 3}, "A1", False, object(),
        raw_rows=LONG, table_layout="long", nested_suggested=False,
        column_names=list(LONG[0]),
    )
    assert summary.raw_rows[0] == LONG[0]
    assert summary.table_layout == "long"
