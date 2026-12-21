"""Letter marks: a, b, ab over the groups, from the pairwise comparisons."""
from __future__ import annotations

import itertools

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from xstars import artifacts
from xstars.config import AnnotationFormat, ChartType, ComparisonMode, PrismConfig, StatsMethod
from xstars.letters import compact_letters, letter_names, means_order
from xstars.plot_engine import PlotEngine
from xstars.stats_engine import StatsEngine


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "Ctrl": rng.normal(10, 1, 6), "A": rng.normal(13, 1, 6),
        "B": rng.normal(11.5, 1, 6), "C": rng.normal(10.3, 1, 6),
    })


def _letters_config(**settings) -> PrismConfig:
    return PrismConfig(annotation_format=AnnotationFormat.LETTERS, **settings)


def test_no_difference_gives_every_group_a():
    assert compact_letters(["x", "y", "z"], []) == {"x": "a", "y": "a", "z": "a"}


def test_all_different_gives_each_group_its_own_letter():
    order = ["x", "y", "z"]
    letters = compact_letters(order, itertools.combinations(order, 2))
    assert letters == {"x": "a", "y": "b", "z": "c"}


def test_overlapping_groups_share_letters():
    # Only the extremes differ: the middle group belongs to both.
    assert compact_letters(["hi", "mid", "lo"], [("hi", "lo")]) == {
        "hi": "a", "mid": "ab", "lo": "b",
    }


def test_letters_follow_the_order_given_not_the_pair_order():
    assert compact_letters(["hi", "lo"], [("lo", "hi")]) == {"hi": "a", "lo": "b"}


def test_uppercase_letters():
    assert compact_letters(["x", "y"], [("x", "y")], uppercase=True) == {"x": "A", "y": "B"}


def test_letter_names_continue_after_z():
    names = letter_names(28)
    assert names[:3] == ["a", "b", "c"]
    assert names[25:] == ["z", "aa", "ab"]


def test_unknown_group_is_refused():
    with pytest.raises(ValueError, match="no mean"):
        compact_letters(["x", "y"], [("x", "q")])


def test_means_order_is_largest_first_and_stable():
    assert means_order({"a": 1.0, "b": 3.0, "c": 3.0, "d": 2.0}) == ["b", "c", "d", "a"]


@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_letters_are_valid_for_every_small_pattern(k):
    order = [f"g{i}" for i in range(k)]
    pairs = list(itertools.combinations(order, 2))
    rng = np.random.default_rng(k)
    masks = (
        itertools.product((False, True), repeat=len(pairs)) if k <= 4
        else (rng.random(len(pairs)) < 0.5 for _ in range(300))
    )
    for mask in masks:
        differ = {pair for pair, on in zip(pairs, mask, strict=True) if on}
        letters = compact_letters(order, differ)
        for a, b in pairs:
            assert bool(set(letters[a]) & set(letters[b])) != ((a, b) in differ)


def test_engine_gives_letters_from_the_tukey_comparisons():
    result = StatsEngine(_letters_config()).analyze(_frame())
    assert result.method == "One-way ANOVA + Tukey"
    assert result.control_group is None  # all pairs, although "Ctrl" is recognised
    assert result.letters == {"Ctrl": "c", "A": "a", "B": "b", "C": "bc"}
    for pair in result.pairs:
        shared = set(result.letters[pair.group_a]) & set(result.letters[pair.group_b])
        assert bool(shared) == (pair.p_value >= 0.05)
    summary = dict(result.summary[:-1])
    assert summary["Letters"] == "Ctrl c; A a; B b; C bc"
    assert result.summary[-1] == [
        "Note",
        "Groups that share a letter are not significantly different (Tukey, P < 0.05).",
    ]


def test_letters_do_not_change_the_p_values():
    frame = _frame()
    stars = StatsEngine(PrismConfig(comparisons=ComparisonMode.ALL_PAIRS)).analyze(frame)
    letters = StatsEngine(_letters_config()).analyze(frame)
    assert letters.p_values == stars.p_values
    assert stars.letters == {}


def test_letters_follow_alpha():
    frame = _frame()
    strict = StatsEngine(_letters_config(alpha=0.0001)).analyze(frame)
    assert strict.letters["B"] != StatsEngine(_letters_config()).analyze(frame).letters["B"]
    assert "P < 0.0001" in strict.summary[-1][1]


def test_letters_refuse_control_only_comparisons():
    config = _letters_config(comparisons=ComparisonMode.VS_CONTROL, control_group="Ctrl")
    with pytest.raises(ValueError, match="Letters need every pair"):
        StatsEngine(config).analyze(_frame())


def test_two_groups_get_letters_from_the_test():
    result = StatsEngine(_letters_config()).analyze(_frame()[["Ctrl", "A"]])
    assert result.letters == {"Ctrl": "b", "A": "a"}
    assert "Unpaired t-test" in result.summary[-1][1]


def test_rank_tests_rank_the_groups_by_mean_rank():
    frame = _frame()
    frame.loc[0, "C"] = 500.0  # one outlier lifts the mean, not the ranks
    result = StatsEngine(_letters_config(stats_method=StatsMethod.NONPARAMETRIC)).analyze(frame)
    assert result.method == "Kruskal-Wallis + Dunn"
    assert result.letters["A"].startswith("a")


def test_paired_data_get_letters():
    result = StatsEngine(_letters_config(paired=True)).analyze(_frame())
    assert set(result.letters) == {"Ctrl", "A", "B", "C"}
    assert result.letters["A"] == "a"


@pytest.mark.parametrize("chart", [ChartType.BAR_SCATTER, ChartType.BOX, ChartType.VIOLIN])
def test_figure_draws_letters_instead_of_brackets(chart):
    config = _letters_config(chart_type=chart)
    frame = _frame()
    result = StatsEngine(config).analyze(frame)
    figure = PlotEngine(config).plot(frame, result)
    axes = figure.axes[0]
    marks = [t for t in axes.texts if t.get_gid() == "significance_letters"]
    assert [t.get_text() for t in marks] == ["c", "a", "b", "bc"]
    assert [round(t.get_position()[0]) for t in marks] == [0, 1, 2, 3]
    assert not [line for line in axes.lines if line.get_gid() == "significance_bracket"]
    assert not [t for t in axes.texts if t.get_gid() == "significance_label"]
    # Each mark sits above everything drawn for its group and inside the canvas.
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for i, mark in enumerate(marks):
        box = mark.get_window_extent(renderer)
        assert box.y0 > axes.transData.transform((i, float(frame.iloc[:, i].max())))[1]
        assert box.y1 <= figure.bbox.y1


def test_letters_survive_the_artifact_round_trip():
    result = StatsEngine(_letters_config()).analyze(_frame())
    restored = artifacts._stats_from_dict(artifacts._stats_to_dict(result))
    assert restored is not None
    assert restored.letters == result.letters


def test_statistics_saved_before_letters_restore_without_them():
    snapshot = artifacts._stats_to_dict(StatsEngine(PrismConfig()).analyze(_frame()))
    assert snapshot is not None
    del snapshot["letters"]
    restored = artifacts._stats_from_dict(snapshot)
    assert restored is not None and restored.letters == {}
