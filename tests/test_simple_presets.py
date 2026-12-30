"""LDH, dual luciferase and migration / invasion / colony presets (1.8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xstars import api
from xstars.application.analysis import (
    analyze_dataframe,
    build_preset_options,
    fill_preset_groups,
    processed_data_suffix,
)
from xstars.config import CountReadout, ExperimentPreset, PrismConfig
from xstars.last_run import describe
from xstars.methods_text import _processing
from xstars.presets import get_preset
from xstars.presets.ldh import LDHOptions, guess_max_group, guess_spontaneous_group
from xstars.presets.luciferase import LuciferaseOptions
from xstars.presets.migration import MigrationOptions

LDH = pd.DataFrame({
    "Spontaneous": [0.20, 0.22, 0.24],
    "Drug 1 uM": [0.50, 0.55, 0.60],
    "Drug 10 uM": [0.80, 0.82, 0.84],
    "Maximum": [1.20, 1.22, 1.24],
})
# Firefly on top, Renilla of the same wells below
LUCIFERASE = pd.DataFrame({
    "Vector": [1000.0, 1200.0, 900.0, 500.0, 600.0, 300.0],
    "WT": [400.0, 500.0, 450.0, 400.0, 500.0, 300.0],
    "Mut": [1100.0, 900.0, 1500.0, 500.0, 300.0, 600.0],
})
COUNTS = pd.DataFrame({
    "Control": [180.0, 200.0, 220.0],
    "siRNA-1": [90.0, 100.0, 110.0],
    "siRNA-2": [120.0, 100.0, 140.0],
})
# Wound areas: 0 h on top, 24 h below
WOUNDS = pd.DataFrame({
    "Control": [100.0, 120.0, 80.0, 40.0, 60.0, 20.0],
    "Drug": [100.0, 100.0, 100.0, 80.0, 90.0, 70.0],
})


def run(frame, preset, **settings):
    config = PrismConfig(experiment_preset=preset, **settings)
    fill_preset_groups(config, [str(c) for c in frame.columns])
    return analyze_dataframe(frame, config, plot=False)


# --- LDH ---------------------------------------------------------------------

def test_ldh_cytotoxicity_between_spontaneous_and_maximum():
    options = LDHOptions(control_group="Spontaneous", max_group="Maximum")
    out = get_preset(ExperimentPreset.LDH).transform(LDH, options)
    assert list(out.columns) == ["Spontaneous", "Drug 1 uM", "Drug 10 uM"]
    low, high = 0.22, 1.22  # column means
    expected = (LDH["Drug 1 uM"] - low) / (high - low) * 100
    np.testing.assert_allclose(out["Drug 1 uM"], expected)
    assert out["Spontaneous"].mean() == pytest.approx(0.0, abs=1e-12)


def test_ldh_blank_cancels_and_is_not_plotted():
    frame = LDH.assign(Blank=[0.05, 0.06, 0.07])
    preset = get_preset(ExperimentPreset.LDH)
    without = preset.transform(LDH, LDHOptions(control_group="Spontaneous", max_group="Maximum"))
    with_blank = preset.transform(
        frame, LDHOptions(control_group="Spontaneous", max_group="Maximum", blank_group="Blank")
    )
    assert "Blank" not in with_blank.columns
    pd.testing.assert_frame_equal(without, with_blank)


@pytest.mark.parametrize("options, message", [
    (LDHOptions(control_group="Spontaneous"), "maximum release column"),
    (LDHOptions(control_group="Spontaneous", max_group="Lysis"), "not found"),
    (LDHOptions(control_group="Maximum", max_group="Maximum"), "different columns"),
    (LDHOptions(control_group="Drug 10 uM", max_group="Spontaneous"), "must be above"),
])
def test_ldh_rejects_unusable_settings(options, message):
    with pytest.raises(ValueError, match=message):
        get_preset(ExperimentPreset.LDH).transform(LDH, options)


def test_ldh_guesses_its_columns():
    assert guess_max_group(["Spont", "Drug", "Max release"]) == "Max release"
    assert guess_max_group(["自发释放", "药物", "最大释放"]) == "最大释放"
    assert guess_max_group(["Control", "Drug"]) == ""
    assert guess_spontaneous_group(["Low control", "Drug", "High control"]) == "Low control"
    assert guess_max_group(["Max_release", "Drug"]) == "Max_release"
    # treatments named by dose are not release columns
    assert guess_max_group(["Low dose", "High dose", "Maximum"]) == "Maximum"
    assert guess_spontaneous_group(["Low dose", "High dose", "Spontaneous"]) == "Spontaneous"
    assert guess_max_group(["Maxacalcitol", "Control"]) == ""
    for sep in (" ", "_", "-", ".", ""):
        assert guess_spontaneous_group(["Drug", f"Low{sep}control"]) == f"Low{sep}control"
        assert guess_max_group(["Drug", f"High{sep}ctrl"]) == f"High{sep}ctrl"
    config = PrismConfig(experiment_preset=ExperimentPreset.LDH)
    fill_preset_groups(config, ["Blank", "Spontaneous", "Drug", "Maximum"])
    assert (config.preset_control_group, config.preset_max_group, config.preset_blank_group) == (
        "Spontaneous", "Maximum", "Blank")


def test_ldh_control_from_saved_preset_is_the_spontaneous_release():
    """Run Analysis after an LDH run: the saved preset guesses spontaneous release."""
    from xstars.application.analysis import guess_preset_control

    groups = ["Drug", "Untreated", "Spontaneous", "Maximum"]
    assert guess_preset_control(ExperimentPreset.LDH, groups) == "Spontaneous"
    assert guess_preset_control(ExperimentPreset.NONE, groups) == "Untreated"


def test_ldh_analysis_end_to_end():
    result = run(LDH, ExperimentPreset.LDH)
    settings = result.render_config
    assert settings.y_label == "Cytotoxicity (%)"
    assert settings.preset_control_group == "Spontaneous"
    assert list(result.transformed_data.columns) == ["Spontaneous", "Drug 1 uM", "Drug 10 uM"]
    assert processed_data_suffix(settings) == (
        " (Cytotoxicity %; Spontaneous: Spontaneous; Maximum: Maximum)")
    assert "maximum release" in _processing(settings, target="", reference="", standard_curve=None)
    assert describe(settings) == "LDH cytotoxicity, spontaneous Spontaneous, maximum Maximum"


# --- Dual luciferase -----------------------------------------------------------

def test_luciferase_divides_each_well_then_by_the_control():
    out = get_preset(ExperimentPreset.LUCIFERASE).transform(
        LUCIFERASE, LuciferaseOptions(control_group="Vector"))
    vector = np.array([2.0, 2.0, 3.0])
    np.testing.assert_allclose(out["Vector"], vector / vector.mean())
    np.testing.assert_allclose(out["WT"], np.array([1.0, 1.0, 1.5]) / vector.mean())
    np.testing.assert_allclose(out["Mut"], np.array([2.2, 3.0, 2.5]) / vector.mean())
    assert out["Vector"].mean() == pytest.approx(1.0)


def test_luciferase_matches_the_wb_reference_layout():
    """Same math as WB with a reference protein: target / reference, then / control."""
    from xstars.presets.wb import WBOptions

    wb = get_preset(ExperimentPreset.WB).transform(
        LUCIFERASE, WBOptions(control_group="Vector", has_reference=True))
    luc = get_preset(ExperimentPreset.LUCIFERASE).transform(
        LUCIFERASE, LuciferaseOptions(control_group="Vector"))
    pd.testing.assert_frame_equal(wb.reset_index(drop=True), luc)


def test_luciferase_rejects_empty_renilla_and_odd_rows():
    bad = LUCIFERASE.copy()
    bad.loc[4, "WT"] = 0
    with pytest.raises(ValueError, match="Renilla readings must be greater than 0"):
        get_preset(ExperimentPreset.LUCIFERASE).transform(bad, LuciferaseOptions())
    with pytest.raises(ValueError, match="even number of rows"):
        get_preset(ExperimentPreset.LUCIFERASE).transform(
            LUCIFERASE.iloc[:5].assign(WT=[1.0, 2.0, 3.0, 4.0, 5.0]), LuciferaseOptions())


def test_luciferase_analysis_end_to_end():
    result = run(LUCIFERASE, ExperimentPreset.LUCIFERASE)
    assert result.render_config.y_label == "Relative luciferase activity"
    assert result.render_config.preset_control_group == "Vector"
    assert len(result.transformed_data) == 3


# --- Migration / invasion / colony ---------------------------------------------

def test_counts_are_used_as_entered():
    out = get_preset(ExperimentPreset.MIGRATION).transform(COUNTS, MigrationOptions())
    pd.testing.assert_frame_equal(out, COUNTS)


def test_relative_counts_are_percent_of_control():
    out = get_preset(ExperimentPreset.MIGRATION).transform(
        COUNTS, MigrationOptions(control_group="Control", readout=CountReadout.RELATIVE))
    np.testing.assert_allclose(out["siRNA-1"], [45.0, 50.0, 55.0])
    assert out["Control"].mean() == pytest.approx(100.0)


def test_wound_closure():
    out = get_preset(ExperimentPreset.MIGRATION).transform(
        WOUNDS, MigrationOptions(readout=CountReadout.CLOSURE))
    np.testing.assert_allclose(out["Control"], [60.0, 50.0, 75.0])
    np.testing.assert_allclose(out["Drug"], [20.0, 10.0, 30.0])


@pytest.mark.parametrize("readout, label", [
    (CountReadout.COUNT, "Count"),
    (CountReadout.RELATIVE, "Relative to control (%)"),
    (CountReadout.CLOSURE, "Wound closure (%)"),
])
def test_migration_y_label_follows_the_readout(readout, label):
    frame = WOUNDS if readout is CountReadout.CLOSURE else COUNTS
    result = run(frame, ExperimentPreset.MIGRATION, preset_count_readout=readout)
    assert result.render_config.y_label == label


# --- Hosts and settings ---------------------------------------------------------

@pytest.mark.parametrize("preset, table, settings", [
    ("ldh", LDH, {}),
    ("luciferase", LUCIFERASE, {}),
    ("migration", COUNTS, {"preset_count_readout": "relative"}),
])
def test_api_runs_each_preset(preset, table, settings):
    result = api.analyze(table, preset=preset, plot=False, **settings)
    assert result.preset == preset
    assert result.analyses[0].stats.pairs


def test_build_preset_options_maps_the_new_fields():
    config = PrismConfig(experiment_preset=ExperimentPreset.LDH, preset_control_group="S",
                         preset_max_group="M", preset_blank_group="B")
    assert build_preset_options(config) == LDHOptions(control_group="S", max_group="M",
                                                      blank_group="B")
    config = PrismConfig(experiment_preset=ExperimentPreset.MIGRATION,
                         preset_count_readout=CountReadout.CLOSURE)
    assert build_preset_options(config).readout is CountReadout.CLOSURE


def test_new_preset_fields_are_not_saved_as_defaults(tmp_path):
    path = tmp_path / "settings.json"
    PrismConfig(experiment_preset=ExperimentPreset.LDH, preset_max_group="Max",
                preset_count_readout=CountReadout.CLOSURE).save(path)
    loaded = PrismConfig.load(path)
    assert loaded.experiment_preset is ExperimentPreset.LDH
    assert loaded.preset_max_group == ""
    assert loaded.preset_count_readout is CountReadout.COUNT


def test_figure_settings_round_trip_with_the_new_fields():
    from xstars.artifacts import _config_from_dict, _config_to_dict

    config = PrismConfig(experiment_preset=ExperimentPreset.MIGRATION,
                         preset_count_readout=CountReadout.RELATIVE)
    restored = _config_from_dict(_config_to_dict(config))
    assert restored.preset_count_readout is CountReadout.RELATIVE
    older = _config_to_dict(PrismConfig())
    del older["preset_max_group"], older["preset_count_readout"]
    assert _config_from_dict(older).preset_count_readout is CountReadout.COUNT


@pytest.mark.parametrize("command, preset", [
    ("run_ldh", ExperimentPreset.LDH),
    ("run_luciferase", ExperimentPreset.LUCIFERASE),
    ("run_migration", ExperimentPreset.MIGRATION),
    ("run_superplot", ExperimentPreset.SUPERPLOT),
])
def test_wps_worker_preselects_the_preset(command, preset):
    from xstars.application.contracts import Command, SelectionPayload
    from xstars.application.worker import _configure_preset

    selection = SelectionPayload.from_dict({
        "version": "1.0", "sheet": "Sheet1", "address": "$A$1:$D$4",
        "values": [list(LDH.columns), *LDH.values.tolist()],
    })
    config = PrismConfig()
    _configure_preset(Command(command), selection, config)
    assert config.experiment_preset is preset
    assert config.preset_max_group == ("Maximum" if preset is ExperimentPreset.LDH else "")
