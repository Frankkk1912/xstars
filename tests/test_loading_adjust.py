"""Loading Control Adjustment (1.9): first blot's signals -> next gel's volumes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from xstars.tools.loading_adjust import (
    AdjustSettings,
    adjust_loading,
    default_tolerance,
    read_signals,
)

NAMES = ["Ctrl-1", "Ctrl-2", "Ctrl-3", "TGFb-1", "TGFb-2", "TGFb-3"]
ONE = [18200, 17650, 12900, 18900, 24800, 17900]
LOADS = ["5 µg", "10 ug", "20 µg", "30 µg", "40 µg"]
SERIES = [9800, 17600, 26000, 28800, 29900]


def _adjust(rows, names=NAMES, **settings):
    signals = read_signals([names, *rows])
    settings.setdefault("tolerance", default_tolerance(signals.blots))
    return adjust_loading(signals, AdjustSettings(**settings))


def _column(table, name):
    return table.rows[name].tolist()


def test_weak_and_strong_lanes_are_corrected_and_the_rest_left_alone():
    table = _adjust([ONE])
    median = (17900 + 18200) / 2
    assert _column(table, "Factor") == [
        1, 1, round(median / 12900, 2), 1, round(median / 24800, 2), 1]
    assert _column(table, "Mix (µL)") == [10, 10, 14.0, 10, 7.3, 10]
    assert _column(table, "1× loading buffer (µL)") == [4, 4, 0, 4, 6.7, 4]
    assert set(_column(table, "Total (µL)")) == {14.0}
    assert not table.warnings
    assert "CV of blots (%)" not in table.rows
    assert "20 µg per lane" in " ".join(table.notes)


def test_volume_follows_the_formula_for_any_exposure():
    plain = _adjust([ONE], tolerance=0)
    scaled = _adjust([[value * 3.7 for value in ONE]], tolerance=0)
    assert plain.values() == scaled.values()
    # corrected volume × signal is the same in every lane
    even = np.array(_column(plain, "Mix (µL)")) * np.array(ONE)
    assert even == pytest.approx(even.mean(), rel=0.01)


def test_blots_are_compared_within_themselves_then_averaged():
    longer = [value * 2.5 for value in ONE]
    table = _adjust([ONE, longer], tolerance=20.0)
    assert _column(table, "Factor") == _column(_adjust([ONE]), "Factor")
    assert _column(table, "CV of blots (%)") == [0.0] * 6
    assert default_tolerance(1) == 20 and default_tolerance(2) == 10


def test_blots_that_disagree_change_nothing():
    names = ["a", "b", "c", "d", "e"]
    table = _adjust([[100, 100, 100, 100, 190], [100, 100, 100, 100, 85]], names)
    assert _column(table, "Factor")[-1] == 1
    assert "blots disagree" in _column(table, "Note")[-1]


def test_more_than_two_fold_off_gets_no_volume():
    table = _adjust([[100, 100, 45, 100, 205]], ["a", "b", "c", "d", "e"])
    assert table.values()[3][3:6] == [None, None, None]
    assert math.isnan(_column(table, "Factor")[4])
    assert "measure the protein again" in _column(table, "Note")[2]
    assert set(_column(table, "Total (µL)")[:2]) == {10.0}


def test_a_full_well_reduces_every_lane_alike():
    table = _adjust([ONE], max_volume=12.0)
    assert _column(table, "Mix (µL)") == [8.6, 8.6, 12.0, 8.6, 6.2, 8.6]
    assert set(_column(table, "Total (µL)")) == {12.0}
    assert "reduced to 86%" in " ".join(table.notes)
    assert "17.2 µg per lane" in " ".join(table.notes)


def test_a_chosen_reference_is_never_changed():
    table = _adjust([ONE], reference="Ctrl-3")
    assert _column(table, "Relative signal")[2] == 1
    assert _column(table, "Mix (µL)")[2] == 10
    with pytest.raises(ValueError, match="not in the selection"):
        _adjust([ONE], reference="nobody")
    with pytest.raises(ValueError, match="reference sample has no signal"):
        _adjust([[18200, 17650, None, 18900, 24800, 17900]], reference="Ctrl-3")


def test_a_shifted_group_is_reported_not_trusted():
    shifted = [17900, 18600, 17300, 25200, 26800, 24500]
    table = _adjust([shifted])
    assert len(table.warnings) == 1
    assert table.warnings[0].startswith("TGFb is 41% higher")
    # overlapping groups, and small shifts, are not
    assert not _adjust([ONE]).warnings
    assert not _adjust([[100, 101, 102, 110, 111, 112]]).warnings
    three = ["A1", "A2", "B1", "B2", "C1", "C2"]
    low = _adjust([[100, 105, 98, 103, 60, 62]], three).warnings
    assert len(low) == 1 and low[0].startswith("C is") and "lower" in low[0]


def test_dilution_series_uncovers_what_saturation_hides():
    greys = [26100, 25700, 21800, 26400, 27200, 25900]
    plain = _adjust([greys])
    assert set(_column(plain, "Factor")) == {1.0}  # only 16% weaker to the eye
    table = _adjust([[*greys, *SERIES]], [*NAMES, *LOADS])
    load = 10 + (21800 - 17600) / (26000 - 17600) * 10  # 15 µg
    middle = np.median(np.interp(greys, SERIES, [5, 10, 20, 30, 40]))
    assert _column(table, "Relative signal")[2] == round(load / middle, 2) == 0.75
    assert _column(table, "Factor")[2] == round(middle / load, 2)
    assert len(table.rows) == 6  # the series lanes are not samples


def test_a_flat_series_warns_and_a_signal_off_it_gets_no_volume():
    greys = [28900, 28800, 28500, 29000, 29200, 31000]
    table = _adjust([[*greys, *SERIES]], [*NAMES, *LOADS])
    assert any("close to saturation" in text for text in table.warnings)
    assert "outside the dilution series" in _column(table, "Note")[5]
    with pytest.raises(ValueError, match="does not rise"):
        _adjust([[*greys, 28000, 29000, 28900, 28950, 28990]], [*NAMES, *LOADS])


def test_reading_the_selection():
    signals = read_signals([
        [None, "a", "b", "c", "5 μg", "10 ug", "10 UG", "20 µg"],
        ["blot 1", 100, "n.d.", 120, 10, 20, 24, 40],
        [None, None, None, None, None, None, None, None],
        ["blot 2", 0, 90, 110, 11, 21, 25, 44],
    ])
    assert signals.samples == ["a", "b", "c"] and signals.blots == 2
    assert signals.loads.tolist() == [5, 10, 20]
    assert signals.series[0].tolist() == [10, 22, 40]
    assert math.isnan(signals.values[0, 1]) and math.isnan(signals.values[1, 0])
    # numbered blots under a "Blot" header are not a sample
    assert read_signals([["Blot", "a", "b"], [1, 5, 6], [2, 5, 7]]).samples == ["a", "b"]


@pytest.mark.parametrize("table, message", [
    ([["a", "b"]], "at least one row"),
    ([["a"], [1]], "at least two samples"),
    ([["a", "a", "b"], [1, 2, 3]], "repeated: a"),
    ([["a", None, "b"], [1, 2, 3]], "no sample name"),
    ([["a", "b"], ["x", 0]], "No loading control signals"),
    ([["a", "b", "c", "d"], [1, 2, None, None], [None, None, 3, 4]], "within a blot"),
    ([["a", "b", "5 µg", "10 µg"], [1, 2, 3, 4]], "at least 3 loads"),
])
def test_selections_that_cannot_be_used(table, message):
    with pytest.raises(ValueError, match=message):
        read_signals(table)


@pytest.mark.parametrize("settings", [
    {"tolerance": 60}, {"lane_volume": 0}, {"concentration": math.nan},
    {"lane_volume": 25.0, "max_volume": 20.0},
])
def test_settings_out_of_range(settings):
    with pytest.raises(ValueError):
        _adjust([ONE], **settings)


def test_block_is_a_rectangle_with_the_reminder():
    block = _adjust([ONE]).block()
    assert block[0][0] == "Loading Control Adjustment"
    assert len({len(line) for line in block}) == 1
    assert any("its own loading control" in str(line[1]) for line in block)
    assert not any(isinstance(cell, float) and math.isnan(cell) for line in block for cell in line)


def test_correcting_one_noisy_blot_is_worse_than_averaging_three():
    """Why small differences are left alone: the correction carries the blot's noise."""
    rng = np.random.default_rng(1)

    def spread(blots, correct):
        out = []
        for _ in range(300):
            load = np.exp(rng.normal(0, 0.10, 6))
            rows = [load * np.exp(rng.normal(0, 0.15, 6)) for _ in range(blots)]
            if correct:
                table = _adjust([list(r) for r in rows], tolerance=0, lane_volume=100, max_volume=1000)
                load = load * np.array(_column(table, "Mix (µL)"), dtype=float)
            out.append(np.nanstd(load, ddof=1) / np.nanmean(load))
        return float(np.mean(out))

    before = spread(1, False)
    assert spread(1, True) > before > spread(3, True)


def test_the_worker_writes_the_table_under_the_selection(tmp_path):
    from xstars.application.contracts import SCHEMA_VERSION
    from xstars.application.worker import WorkerCancelled, execute_request

    request = {
        "version": SCHEMA_VERSION, "command": "run_adjust_loading", "config": {},
        "cancelPath": str(tmp_path / "cancel"),
        "selection": {"version": SCHEMA_VERSION, "sheet": "S", "address": "B2:G3",
                      "values": [NAMES, ONE]},
    }
    result = execute_request(
        request, tmp_path, adjust_loading_dialog=lambda _signals: AdjustSettings())
    table = result["writebackPlan"]["tables"][0]
    assert table["startCell"] == "B6"
    assert table["values"][0][0] == "Loading Control Adjustment"
    with pytest.raises(WorkerCancelled):
        execute_request(request, tmp_path, adjust_loading_dialog=lambda _signals: None)


def test_api_gives_the_same_table():
    import pandas as pd

    from xstars import api

    frame = api.adjust_loading(pd.DataFrame([ONE], columns=NAMES))
    assert frame.equals(_adjust([ONE]).rows)
    assert frame.attrs["warnings"] == [] and frame.attrs["notes"]
    two = api.adjust_loading([NAMES, ONE, ONE], lane_volume=12, reference="Ctrl-1")
    assert "differences within 10%" in two.attrs["notes"][0]
    assert two["Mix (µL)"][0] == 12


# -- the window ------------------------------------------------------------------


@pytest.fixture
def dialog(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from xstars import protocol_file
    from xstars.tools.loading_adjust_dialog import LoadingAdjustDialog

    monkeypatch.setattr(protocol_file, "PROTOCOL_DIR", tmp_path / "protocols")
    monkeypatch.setattr(protocol_file, "LAST_PATH", tmp_path / "last.json")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    made = LoadingAdjustDialog(read_signals([NAMES, ONE]))
    made._root = root
    made._build_ui()
    yield made
    try:
        root.destroy()
    except tk.TclError:
        pass


def test_window_returns_the_settings(dialog):
    assert dialog._vars["tolerance"].get() == "20"
    dialog._reference_combo.current(3)
    dialog._vars["lane_volume"].set("12")
    assert dialog._plot.find_all()
    dialog._on_ok()
    assert dialog.result == AdjustSettings(reference="Ctrl-3", lane_volume=12.0)


def test_window_says_what_is_wrong(dialog, monkeypatch):
    from xstars.tools import loading_adjust_dialog

    seen = []
    monkeypatch.setattr(loading_adjust_dialog.messagebox, "showerror",
                        lambda _title, text, **_kw: seen.append(text))
    dialog._vars["lane_volume"].set("lots")
    assert "Lane volume must be a number" in dialog._status.cget("text")
    dialog._on_ok()
    assert dialog.result is None and seen


def test_window_starts_from_the_last_bca_protocol(tmp_path, monkeypatch):
    pytest.importorskip("tkinter")
    from xstars import protocol_file
    from xstars.tools.loading_adjust_dialog import starting_settings
    from xstars.tools.protein_loading import LoadingProtocol

    monkeypatch.setattr(protocol_file, "PROTOCOL_DIR", tmp_path / "protocols")
    monkeypatch.setattr(protocol_file, "LAST_PATH", tmp_path / "last.json")
    assert starting_settings(1) == AdjustSettings()
    protocol_file.keep(protocol_file.ProtocolFile(
        "bca-loading", "Mass", LoadingProtocol(target="mass", mass_per_lane=30, lane_volume=25)))
    protocol_file.remember("Mass", True)
    start = starting_settings(3)
    assert (start.tolerance, start.lane_volume, start.max_volume) == (10, 25, 25)
    assert start.concentration == 1.2
