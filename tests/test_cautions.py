"""Notes that a test may not fit the design; they never change a result."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xstars import api
from xstars.config import ComparisonMode, DataType, GroupedStats, PrismConfig, StatsMethod
from xstars.stats_engine import StatsEngine
from xstars.two_way import analyze_grouped

RATIOS = {"Control": [1, 1, 1], "Drug": [1.9, 1.4, 2.3]}
# The last group is small and varies about three times as much
SPREAD = {
    "Control": [10.1, 9.2, 10.8, 9.7, 10.5, 9.9],
    "Low": [11.0, 10.2, 11.6, 10.4, 11.1, 10.8],
    "High": [9.0, 14.5, 12.0],
}


def frame(groups):
    return pd.DataFrame({name: pd.Series(values, dtype=float) for name, values in groups.items()})


def cautions(groups, **settings):
    result = StatsEngine(PrismConfig(**settings)).analyze(frame(groups))
    noted = [row[1] for row in result.summary if row[0] == "Note"]
    assert all(text in noted for text in result.cautions)
    return result.cautions


@pytest.mark.parametrize("constant", [1, 100])
@pytest.mark.parametrize("method", [StatsMethod.AUTO, StatsMethod.NONPARAMETRIC])
def test_control_that_is_constant(constant, method):
    groups = {name: [v * constant for v in values] for name, values in RATIOS.items()}
    (text,) = cautions(groups, stats_method=method)
    assert text.startswith(f"Every value of Control is {constant}. ")
    assert "choose Paired" in text


def test_constant_control_among_several_groups():
    (text,) = cautions({**RATIOS, "Drug 2": [0.8, 1.2, 1.5]})
    assert "Every value of Control is 1." in text


@pytest.mark.parametrize("groups, settings", [
    (RATIOS, {"paired": True}),
    (RATIOS, {"stats_method": StatsMethod.WELCH}),
    ({"Control": [1.1, 0.9, 1.0], "Drug": [1.9, 1.4, 2.3]}, {}),  # ÷ the control mean
    ({"Control": [0.5, 0.5, 0.5], "Drug": [1.9, 1.4, 2.3]}, {}),  # constant, but no ratio
    ({"Control": [1, 1, 1], "Drug": [4, 7, 12]}, {}),  # counts
    ({"Control": [1, 1, 1, 1], "Drug": [2, 3, 3, 4]}, {"data_type": DataType.ORDINAL}),
])
def test_no_note_about_the_control(groups, settings):
    assert cautions(groups, **settings) == []


def test_small_group_with_a_large_spread():
    (text,) = cautions(SPREAD)
    assert text.startswith("High varies much more")
    assert "Welch's ANOVA" in text


def test_two_groups_name_the_two_group_test():
    rows = {"A": [10.1, 9.2, 10.8, 9.7, 10.5, 9.9, 10.2, 10.0], "B": [6.0, 14.5, 11.0]}
    (text,) = cautions(rows)
    assert text.startswith("B varies") and "Welch's t-test" in text


@pytest.mark.parametrize("groups, settings", [
    (SPREAD, {"stats_method": StatsMethod.WELCH}),
    (SPREAD, {"stats_method": StatsMethod.NONPARAMETRIC}),
    # Equal sizes: Welch's test gains little
    ({name: values[:3] for name, values in SPREAD.items()}, {}),
    # The large group varies most: the test is then cautious, not too bold
    ({"Control": [9, 14.5, 12, 7, 16, 11], "Low": [10.1, 10.4, 10.2], "High": [11, 11.2, 11.1]}, {}),
    # Unequal sizes, similar spread
    ({**SPREAD, "High": [12.0, 12.8, 11.5]}, {}),
])
def test_no_note_about_the_spread(groups, settings):
    assert cautions(groups, **settings) == []


def test_comparisons_with_a_control():
    groups = {
        "Control": [10.1, 9.2, 10.8, 9.7, 10.5, 9.9, 10.2, 10.4], "Low": [11.0, 10.2, 11.6],
        "High": [9.0, 14.5, 12.0],
    }
    (text,) = cautions(groups, comparisons=ComparisonMode.VS_CONTROL, control_group="Control")
    assert text.startswith("High")


@pytest.mark.parametrize("groups", [RATIOS, SPREAD])
def test_notes_do_not_change_the_numbers(groups, monkeypatch):
    data = frame(groups)
    noted = StatsEngine(PrismConfig()).analyze(data)
    assert noted.cautions
    monkeypatch.setattr("xstars.stats_engine.own_control_caution", lambda *a: [])
    monkeypatch.setattr("xstars.stats_engine.unequal_spread_caution", lambda *a: [])
    plain = StatsEngine(PrismConfig()).analyze(data)
    assert plain.cautions == []
    assert (plain.method, plain.omnibus_p, plain.pairs) == (noted.method, noted.omnibus_p, noted.pairs)
    assert [r for r in noted.summary if r[0] != "Note"] == [r for r in plain.summary if r[0] != "Note"]


def test_wb_preset_notes_only_unmatched_rows():
    rows = [["Control", "Drug"], [1, 1.9], [1, 1.4], [1, 2.3]]
    free = api.analyze(rows, "wb", plot=False).stats
    matched = api.analyze(rows, "wb", settings={"preset_wb_matched": True}, plot=False).stats
    assert len(free.cautions) == 1 and matched.cautions == []
    assert matched.log_ratios


def grouped():
    rng = np.random.default_rng(3)
    rows = [[cell, 1.0, *rng.normal(1.5, 0.3, 2)] for cell in ("A", "A", "A", "B", "B", "B")]
    return pd.DataFrame(rows, columns=["Cell", "Control", "Low", "High"])


def test_two_way_control_that_is_constant():
    result = analyze_grouped(grouped(), PrismConfig(grouped_stats=GroupedStats.TWO_WAY))
    (text,) = result.cautions
    assert "analyse each Cell separately with Paired" in text
    assert ["Note", text] in result.summary


def test_each_cluster_is_named():
    result = analyze_grouped(grouped(), PrismConfig(grouped_stats=GroupedStats.PER_CLUSTER))
    assert [text.split(":")[0] for text in result.cautions] == ["A", "B"]
