"""The LDH, dual luciferase and migration presets in the settings windows (1.8)."""

from __future__ import annotations

import gc
from contextlib import suppress
from unittest.mock import patch

import pytest

pytest.importorskip("tkinter")

import tkinter as tk

from xstars.config import CountReadout, ExperimentPreset, PrismConfig
from xstars.ui_dialog import (
    PRESET_LABELS,
    SelectionSummary,
    SettingsDialog,
    TransformOnlyDialog,
)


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
    window = SettingsDialog([], {}, base_config=PrismConfig(), request_selection=None)
    window._root = root
    window._build_ui()
    yield window
    with suppress(tk.TclError):
        root.destroy()
    del window
    gc.collect()


def choose(window, groups, preset):
    window._apply_data(SelectionSummary(groups, dict.fromkeys(groups, 3), "A1", False, object()))
    window._exp_var.set(PRESET_LABELS[preset])


def submit(window):
    with patch.object(PrismConfig, "save"), patch("xstars.ui_dialog.save_last_run"):
        window._on_ok()
    return window.result


def test_the_dropdown_lists_the_new_presets_after_elisa():
    labels = list(PRESET_LABELS.values())
    assert labels[labels.index("ELISA") + 1:] == [
        "LDH Cytotoxicity", "Dual Luciferase", "Migration / Invasion / Colony",
        "IF / IHC SuperPlot",
    ]
    assert set(PRESET_LABELS) == set(ExperimentPreset)


def test_ldh_guesses_spontaneous_maximum_and_blank(dialog):
    choose(dialog, ["Blank", "Spontaneous", "Drug", "Maximum"], ExperimentPreset.LDH)
    assert dialog._simple.ldh_frame.winfo_manager()
    assert not dialog._cck8_frame.winfo_manager()
    assert dialog._control_combo.get() == "Spontaneous"  # compared with it
    result = submit(dialog)
    assert result.experiment_preset is ExperimentPreset.LDH
    assert result.preset_control_group == "Spontaneous"
    assert result.preset_max_group == "Maximum"
    assert result.preset_blank_group == "Blank"


def test_ldh_choices_are_kept(dialog):
    choose(dialog, ["Untreated", "Drug", "Lysed", "Medium"], ExperimentPreset.LDH)
    dialog._simple.ldh_blank_var.set("Medium")
    dialog._simple.ldh_max_var.set("Lysed")
    result = submit(dialog)
    assert (result.preset_control_group, result.preset_max_group, result.preset_blank_group) == (
        "Untreated", "Lysed", "Medium")


def test_luciferase_takes_its_control(dialog):
    choose(dialog, ["Vector", "WT", "Mut"], ExperimentPreset.LUCIFERASE)
    dialog._simple.luciferase_control_var.set("WT")
    result = submit(dialog)
    assert result.experiment_preset is ExperimentPreset.LUCIFERASE
    assert result.preset_control_group == "WT"
    assert result.preset_max_group == ""


@pytest.mark.parametrize("label, readout", [
    ("Count (as entered)", CountReadout.COUNT),
    ("% of control", CountReadout.RELATIVE),
    ("Wound closure (%)", CountReadout.CLOSURE),
])
def test_migration_readout(dialog, label, readout):
    choose(dialog, ["Control", "siRNA-1", "siRNA-2"], ExperimentPreset.MIGRATION)
    dialog._simple.migration_readout_var.set(label)
    result = submit(dialog)
    assert result.experiment_preset is ExperimentPreset.MIGRATION
    assert result.preset_count_readout is readout
    assert result.preset_control_group == "Control"


def test_a_new_selection_refreshes_the_choices(dialog):
    choose(dialog, ["Spontaneous", "Drug", "Maximum"], ExperimentPreset.LDH)
    choose(dialog, ["Low", "Drug A", "Drug B", "Max"], ExperimentPreset.LDH)
    simple = dialog._simple
    assert list(simple.ldh_max_combo.cget("values")) == ["Low", "Drug A", "Drug B", "Max"]
    assert simple.ldh_control_var.get() == "Low"
    assert simple.ldh_max_var.get() == "Max"


def test_transform_only_offers_the_new_presets():
    root = _root()
    window = TransformOnlyDialog(["Spontaneous", "Drug", "Maximum"],
                                 dict.fromkeys(["Spontaneous", "Drug", "Maximum"], 3),
                                 base_config=PrismConfig())
    window._root = root
    try:
        window._build_ui()
        window._exp_var.set(PRESET_LABELS[ExperimentPreset.LDH])
        assert window._simple.ldh_frame.winfo_manager()
        with patch.object(PrismConfig, "load", return_value=PrismConfig()):
            window._on_ok()
        result = window.result
        assert result.experiment_preset is ExperimentPreset.LDH
        assert (result.preset_control_group, result.preset_max_group) == ("Spontaneous", "Maximum")
    finally:
        with suppress(tk.TclError):
            root.destroy()
        gc.collect()
