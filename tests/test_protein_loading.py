"""Protein loading table (BCA) from the standard curve tool, from 1.8.

Synthetic plate: a linear standard curve OD = 0.1 + 0.8 * c (c in µg/µL),
so each well's concentration is known exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from xstars.tools.protein_loading import LoadingProtocol, loading_table
from xstars.tools.standard_curve import fit_standard_curve

STANDARDS = np.array([0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])


def od(c):
    return 0.1 + 0.8 * np.asarray(c, dtype=float)


@pytest.fixture
def fit():
    return fit_standard_curve(STANDARDS, od(STANDARDS), "linear")


def samples(**wells):
    return pd.DataFrame({name: od(conc) for name, conc in wells.items()})


def row(table, name):
    return table.rows.set_index("Sample").loc[name]


def test_default_protocol_matches_hand_arithmetic(fit):
    # 0.6 µg/µL in the assay, diluted 5x -> stock 3 µg/µL.
    # 2 µg/µL in 100 µL: 200 µg / 3 = 66.7 µL sample, 20 µL 5x buffer, 13.3 µL PBS.
    table = loading_table(fit, samples(A=[0.6, 0.6]), LoadingProtocol())
    a = row(table, "A")
    assert a["Assay (µg/µL)"] == pytest.approx(0.6, abs=1e-4)
    assert a["Stock (µg/µL)"] == pytest.approx(3.0, abs=1e-3)
    assert a["Sample (µL)"] == 66.7
    assert a["Loading buffer (µL)"] == 20.0
    assert a["PBS (µL)"] == 13.3
    assert a["Total (µL)"] == 100.0
    assert a["Protein (µg)"] == pytest.approx(200.1, abs=0.01)  # from the rounded volume
    assert a["Note"] == ""


def test_wells_are_averaged_and_cv_reported(fit):
    table = loading_table(fit, samples(A=[0.5, 0.7]), LoadingProtocol())
    a = row(table, "A")
    assert a["Assay (µg/µL)"] == pytest.approx(0.6, abs=1e-4)
    assert a["CV of wells (%)"] == pytest.approx(100 * np.std([0.5, 0.7], ddof=1) / 0.6, abs=0.1)


def test_average_od_first_gives_same_on_a_line(fit):
    by_od = loading_table(fit, samples(A=[0.5, 0.7]), LoadingProtocol(average="od"))
    assert row(by_od, "A")["Assay (µg/µL)"] == pytest.approx(0.6, abs=1e-4)


def test_too_dilute_sample_gets_no_volumes_and_says_how_far_it_goes(fit):
    # stock 0.5 µg/µL; 80 µL room in 100 µL -> at most 0.4 µg/µL.
    table = loading_table(fit, samples(A=[0.6, 0.6], B=[0.1, 0.1]), LoadingProtocol())
    b = row(table, "B")
    assert pd.isna(b["Sample (µL)"])
    assert "too dilute: at most 0.4 µg/µL" in b["Note"]
    assert row(table, "A")["Note"] == ""


def test_match_lowest_brings_all_to_the_most_dilute(fit):
    table = loading_table(
        fit, samples(A=[0.6, 0.6], B=[0.1, 0.1]), LoadingProtocol(match_lowest=True)
    )
    assert table.target == pytest.approx(0.4)
    b = row(table, "B")
    assert b["Sample (µL)"] == 80.0
    assert b["PBS (µL)"] == 0.0
    assert row(table, "A")["Sample (µL)"] == pytest.approx(13.3)
    assert any("0.4 µg/µL" in note for note in table.notes)


def test_mass_per_lane_with_additive(fit):
    protocol = LoadingProtocol(
        target="mass", mass_per_lane=20, lane_volume=10, lanes=2,
        buffer_strength=4, additive_name="DTT", additive_strength=10, diluent_name="RIPA",
    )
    table = loading_table(fit, samples(A=[0.8, 0.8], B=[0.6, 0.6]), protocol)
    a = row(table, "A")
    # 2 lanes x 10 µL = 20 µL at 2 µg/µL: 40 µg / 4 = 10 µL; 5 µL 4x; 2 µL 10x DTT; 3 µL RIPA
    assert a["Sample (µL)"] == 10.0
    assert a["Loading buffer (µL)"] == 5.0
    assert a["DTT (µL)"] == 2.0
    assert a["RIPA (µL)"] == 3.0
    assert a["Total (µL)"] == 20.0
    # B: 40 µg / 3 = 13.3 µL does not fit in the 13 µL left: at most 1.95 µg/µL
    assert "too dilute: at most 1.95" in row(table, "B")["Note"]


def test_standards_in_ug_per_ml(fit):
    ug_ml = fit_standard_curve(STANDARDS * 1000, od(STANDARDS), "linear")
    table = loading_table(ug_ml, samples(A=[0.6]), LoadingProtocol(standard_unit="ug/mL"))
    assert row(table, "A")["Assay (µg/µL)"] == pytest.approx(0.6, abs=1e-4)


def test_wells_outside_the_standards_are_left_out(fit):
    table = loading_table(fit, samples(A=[0.6, 5.0]), LoadingProtocol())
    a = row(table, "A")
    assert a["Assay (µg/µL)"] == pytest.approx(0.6, abs=1e-4)
    assert "outside the standards" in a["Note"]


def test_sample_with_no_usable_well(fit):
    table = loading_table(fit, samples(A=[5.0, 6.0]), LoadingProtocol())
    a = row(table, "A")
    assert pd.isna(a["Sample (µL)"])
    assert a["Note"]


@pytest.mark.parametrize(
    "changes",
    [
        {"dilution_factor": 0},
        {"final_concentration": -1},
        {"buffer_strength": 1},
        {"lanes": 2.5},
        {"decimals": 7},
        {"fit_method": "exec"},
        {"target": ["concentration"]},
        {"match_lowest": "yes"},
        {"diluent_name": "x" * 41},
        {"target": "mass", "mass_per_lane": 1000, "lane_volume": 1},
        {"buffer_strength": 1.5, "additive_name": "DTT", "additive_strength": 2},
    ],
)
def test_out_of_range_settings_are_refused(changes):
    protocol = LoadingProtocol(**changes)
    assert protocol.problems()
    with pytest.raises(ValueError):
        protocol.check()


def test_settings_round_trip_and_number_types():
    settings = LoadingProtocol(dilution_factor=5, lanes=2.0).to_settings()
    assert settings["dilution_factor"] == 5.0 and isinstance(settings["dilution_factor"], float)
    assert settings["lanes"] == 2 and isinstance(settings["lanes"], int)
    again, unknown = LoadingProtocol.from_settings({**settings, "future": 1})
    assert again.to_settings() == settings
    assert unknown == ["future"]


@pytest.mark.parametrize(
    "changes",
    [
        {"diluent_name": "Sample"},
        {"buffer_name": "PBS"},  # same as the diluent
        {"additive_name": " total "},
        {"buffer_name": "  "},
        {"diluent_name": ""},
    ],
)
def test_reagent_names_that_would_repeat_a_column_are_refused(changes):
    assert LoadingProtocol(**changes).problems()


def test_match_lowest_reaches_very_dilute_samples(fit):
    # stock 0.005 µg/µL: best 0.004 µg/µL, below 2 decimals
    table = loading_table(
        fit, samples(A=[0.6], B=[0.001]), LoadingProtocol(match_lowest=True)
    )
    assert 0 < table.target <= 0.004
    assert not pd.isna(row(table, "B")["Sample (µL)"])


def test_no_measurable_protein_is_reported_not_crashed():
    from xstars.tools.protein_loading import _floor_sig

    assert _floor_sig(1e-322) == 0.0
    assert _floor_sig(0.0123456) == 0.0123
