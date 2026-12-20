"""Two-way ANOVA and the grouped chart drawn from a labeled table."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from xstars import artifacts
from xstars.config import (
    AnnotationFormat,
    ChartType,
    ComparisonMode,
    DataType,
    ExperimentPreset,
    GroupedStats,
    PostHoc,
    PrismConfig,
    StatsMethod,
)
from xstars.plot_engine import PlotEngine
from xstars.stats_engine import StatsEngine
from xstars.two_way import (
    GroupedResult,
    analyze_grouped,
    cluster_frames,
    grouped_frame,
    resolve_mode,
    swap_factors,
    with_swap,
)


def _table(sizes=4, seed=3) -> pd.DataFrame:
    """Time (0 h, 6 h, 24 h) by dose (Control, Low, High), an interaction."""
    rng = np.random.default_rng(seed)
    means = {"0 h": [5, 5, 5], "6 h": [5, 7, 9], "24 h": [5, 9, 14]}
    labels, rows = [], []
    for time, row_means in means.items():
        for _ in range(sizes):
            labels.append(time)
            rows.append([rng.normal(m, 0.8) for m in row_means])
    frame = pd.DataFrame(rows, columns=["Control", "Low", "High"])
    return grouped_frame(labels, frame, "Time")


def _config(**settings) -> PrismConfig:
    return PrismConfig(grouped_chart=True, **settings)


def test_grouped_frame_keeps_the_label_name_and_order():
    table = _table()
    assert list(table.columns) == ["Time", "Control", "Low", "High"]
    assert [name for name, _ in cluster_frames(table)] == ["0 h", "6 h", "24 h"]
    assert cluster_frames(table)[1][1].shape == (4, 3)


def test_grouped_frame_needs_a_label_for_every_row():
    with pytest.raises(ValueError, match="label"):
        grouped_frame(["a"], pd.DataFrame({"x": [1.0, 2.0]}))


def test_balanced_two_way_matches_the_textbook_sums_of_squares():
    table = _table()
    result = analyze_grouped(table, _config())
    grouped = result.grouped
    values = table.drop(columns="Time").to_numpy()
    cells = values.reshape(3, 4, 3)  # time, replicate, dose
    grand = values.mean()
    ss_rows = 12 * ((cells.mean(axis=(1, 2)) - grand) ** 2).sum()
    ss_cols = 12 * ((cells.mean(axis=(0, 1)) - grand) ** 2).sum()
    ss_error = ((cells - cells.mean(axis=1, keepdims=True)) ** 2).sum()
    ss_cells = 4 * ((cells.mean(axis=1) - grand) ** 2).sum()
    rows, columns, interaction = grouped.effects
    assert rows.source == "Time" and columns.source == "Group"
    assert rows.ss == pytest.approx(ss_rows)
    assert columns.ss == pytest.approx(ss_cols)
    assert interaction.ss == pytest.approx(ss_cells - ss_rows - ss_cols)
    assert grouped.residual.ss == pytest.approx(ss_error)
    assert (rows.df, columns.df, interaction.df, grouped.residual.df) == (2, 2, 4, 27)
    assert rows.partial_eta2 == pytest.approx(ss_rows / (ss_rows + ss_error))
    assert interaction.p < 0.001
    assert result.method == "Two-way ANOVA + Dunnett"
    assert result.pairs == []  # the comparisons belong to clusters


def test_comparisons_use_the_pooled_error_within_each_cluster():
    table = _table()
    result = analyze_grouped(table, _config(comparisons=ComparisonMode.ALL_PAIRS))
    grouped = result.grouped
    mse, df = grouped.residual.ms, grouped.residual.df
    late = cluster_frames(table)[2][1]
    pair = grouped.cluster("24 h").pairs[0]
    assert (pair.group_a, pair.group_b, pair.test_name) == ("Control", "Low", "Tukey")
    t = (late["Control"].mean() - late["Low"].mean()) / np.sqrt(mse * (2 / 4))
    assert pair.statistic == pytest.approx(abs(t) * np.sqrt(2))
    from scipy import stats

    assert pair.p_value == pytest.approx(stats.studentized_range.sf(pair.statistic, 3, df))
    # No difference at 0 h, a clear one at 24 h: one family per cluster.
    assert all(p.stars == "ns" for p in grouped.cluster("0 h").pairs)
    assert all(p.p_value < 0.05 for p in grouped.cluster("24 h").pairs)
    assert len(grouped.within_table()) == 9
    assert list(grouped.within_table().columns)[0] == "Time"
    assert result.to_dataframe().equals(grouped.within_table())


def test_a_recognised_control_gets_dunnett_within_each_cluster():
    result = analyze_grouped(_table(), _config())
    assert result.control_group == "Control"
    for cluster in result.grouped.within:
        assert [(p.group_a, p.group_b) for p in cluster.pairs] == [
            ("Control", "Low"), ("Control", "High"),
        ]
        assert all(p.test_name == "Dunnett" for p in cluster.pairs)
    assert "Dunnett vs Control within each Time" in result.decision_path


def test_letters_within_clusters_and_uppercase_between_them():
    config = _config(annotation_format=AnnotationFormat.LETTERS, cluster_letters=True)
    result = analyze_grouped(_table(), config)
    grouped = result.grouped
    assert result.control_group is None  # letters compare every pair
    assert grouped.cluster("0 h").letters == {"Control": "a", "Low": "a", "High": "a"}
    assert grouped.cluster("24 h").letters == {"Control": "c", "Low": "b", "High": "a"}
    assert grouped.between_letters == {"0 h": "C", "6 h": "B", "24 h": "A"}
    notes = [row[1] for row in result.summary if row[0] == "Note"]
    assert any(note.startswith("Lowercase letters") for note in notes)
    assert any(note.startswith("Uppercase letters") for note in notes)
    assert any("interaction is significant" in note for note in notes)


def test_unbalanced_cells_are_reported():
    table = _table().drop(index=[0, 5]).reset_index(drop=True)
    table.loc[0, "Low"] = np.nan
    result = analyze_grouped(table, _config())
    assert dict(map(tuple, result.summary))["Values per cell"] == "2 to 4 (unbalanced)"
    assert result.grouped.residual.df == 29 - 9  # 29 values in 9 cells


def test_every_cell_needs_two_values():
    table = _table(sizes=2)
    table.loc[0, "High"] = np.nan
    with pytest.raises(ValueError, match=r"at least 2 values in every cell.*0 h / High \(1\)"):
        analyze_grouped(table, _config())


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"paired": True}, "unpaired"),
        ({"stats_method": StatsMethod.NONPARAMETRIC}, "no rank"),
        ({"stats_method": StatsMethod.WELCH}, "unequal-variance"),
        ({"data_type": DataType.ORDINAL}, "ordinal"),
        ({"posthoc": PostHoc.GAMES_HOWELL, "comparisons": ComparisonMode.ALL_PAIRS},
         "does not fit a two-way ANOVA"),
        ({"comparisons": ComparisonMode.VS_CONTROL, "control_group": "Nope"},
         "not one of the data columns"),
    ],
)
def test_settings_a_two_way_anova_cannot_follow_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        analyze_grouped(_table(), _config(grouped_stats=GroupedStats.TWO_WAY, **settings))


def _scores() -> pd.DataFrame:
    """Grades 0-4 in three clusters of three groups, six animals a cell."""
    rng = np.random.default_rng(11)
    labels, rows = [], []
    for day, shift in (("Day 1", 0), ("Day 3", 1), ("Day 7", 2)):
        for _ in range(6):
            labels.append(day)
            rows.append([float(min(4, int(rng.integers(0, 3)) + (shift if j else 0)))
                         for j in range(3)])
    frame = pd.DataFrame(rows, columns=["Sham", "Model", "Drug"])
    return grouped_frame(labels, frame, "Day")


def _notes(result) -> list[str]:
    return [row[1] for row in result.summary if row[0] == "Note"]


def test_detected_scores_run_as_asked_and_the_summary_says_so():
    """Auto-detect does not refuse a two-way ANOVA; like a parametric test
    chosen for scores in a one-way analysis, it runs and is noted."""
    scores = _scores()
    result = analyze_grouped(scores, _config(grouped_stats=GroupedStats.TWO_WAY))
    assert result.grouped.mode == "two_way"
    note = next(n for n in _notes(result) if "look like scores" in n)
    assert "whole numbers, 0–4" in note and "each Day separately" in note
    # The numbers are those of the same data called measurements.
    measured = analyze_grouped(
        scores, _config(grouped_stats=GroupedStats.TWO_WAY, data_type=DataType.CONTINUOUS)
    )
    assert [e.p for e in result.grouped.effects] == [e.p for e in measured.grouped.effects]
    assert not any("look like scores" in n for n in _notes(measured))
    # Measurements get no such note, and rules before 1.6 never looked.
    assert not any("look like scores" in n for n in _notes(
        analyze_grouped(_table(), _config(grouped_stats=GroupedStats.TWO_WAY))))
    old = analyze_grouped(
        scores, _config(grouped_stats=GroupedStats.TWO_WAY, analysis_version="1.5.1"))
    assert not any("look like scores" in n for n in _notes(old))


def test_too_few_clusters_or_series_are_refused():
    table = _table()
    with pytest.raises(ValueError, match="at least 2 different labels"):
        analyze_grouped(table[table["Time"] == "0 h"], _config())
    with pytest.raises(ValueError, match="at least 2 data columns"):
        analyze_grouped(table[["Time", "Control"]], _config())


def test_swapping_the_factors_keeps_every_value():
    table = _table()
    swapped = swap_factors(table)
    assert list(swapped.columns) == ["Group", "0 h", "6 h", "24 h"]
    assert [name for name, _ in cluster_frames(swapped)] == ["Control", "Low", "High"]
    config = _config(comparisons=ComparisonMode.ALL_PAIRS, swap_factors=True)
    assert with_swap(table, config)[1] == "Time"
    original = analyze_grouped(table, _config(comparisons=ComparisonMode.ALL_PAIRS)).grouped
    turned = analyze_grouped(swapped, config, "Time").grouped
    assert [e.source for e in turned.effects] == ["Group", "Time", "Interaction"]
    assert turned.effects[0].ss == pytest.approx(original.effects[1].ss)
    assert turned.effects[1].ss == pytest.approx(original.effects[0].ss)
    assert turned.effects[2].ss == pytest.approx(original.effects[2].ss)
    assert turned.residual.ss == pytest.approx(original.residual.ss)


def test_swapping_keeps_uneven_cells():
    table = _table()
    table.loc[0, "Low"] = np.nan
    swapped = swap_factors(table)
    low = cluster_frames(swapped)[1][1]
    assert low["0 h"].notna().sum() == 3 and low["6 h"].notna().sum() == 4


def _two_columns() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    labels, rows = [], []
    for k, day in enumerate(["Day 1", "Day 3", "Day 7", "Day 14"]):
        for _ in range(4):
            labels.append(day)
            rows.append([rng.normal(10, 1), rng.normal(10 + 0.9 * k, 1)])
    return grouped_frame(labels, pd.DataFrame(rows, columns=["Control", "Drug"]), "Time")


def test_two_columns_are_one_family_across_the_clusters():
    # One comparison in each cluster: a family per cluster would correct
    # nothing, so all clusters are one family (Šídák), as in Prism.
    from scipy import stats

    table = _two_columns()
    result = analyze_grouped(table, _config(comparisons=ComparisonMode.ALL_PAIRS))
    grouped = result.grouped
    mse, df = grouped.residual.ms, grouped.residual.df
    assert result.method == "Two-way ANOVA + Šídák" and result.selection == "Auto"
    raw = []
    for name, frame in cluster_frames(table):
        pair = grouped.cluster(name).pairs[0]
        t = (frame["Control"].mean() - frame["Drug"].mean()) / np.sqrt(mse * (2 / 4))
        assert pair.test_name == "Šídák" and pair.statistic == pytest.approx(t)
        raw.append(2 * stats.t.sf(abs(t), df))
        assert pair.p_value == pytest.approx(1 - (1 - raw[-1]) ** 4)
    assert any("one family" in row[1] for row in result.summary if row[0] == "Note")

    # The control named, or Tukey asked for: still the same single comparison.
    control = analyze_grouped(table, _config(comparisons=ComparisonMode.VS_CONTROL,
                                             control_group="Control"))
    assert control.method == "Two-way ANOVA + Šídák"
    assert [c.pairs[0].p_value for c in control.grouped.within] == pytest.approx(
        [c.pairs[0].p_value for c in grouped.within])

    bonferroni = analyze_grouped(table, _config(posthoc=PostHoc.BONFERRONI,
                                                comparisons=ComparisonMode.ALL_PAIRS))
    assert [c.pairs[0].p_value for c in bonferroni.grouped.within] == pytest.approx(
        [min(1.0, 4 * p) for p in raw])
    holm = analyze_grouped(table, _config(posthoc=PostHoc.HOLM_SIDAK,
                                          comparisons=ComparisonMode.ALL_PAIRS))
    smallest = min(c.pairs[0].p_value for c in holm.grouped.within)
    assert smallest == pytest.approx(1 - (1 - min(raw)) ** 4)
    assert all(h.pairs[0].p_value <= s.pairs[0].p_value + 1e-15
               for h, s in zip(holm.grouped.within, grouped.within))


def test_two_columns_letters_follow_the_corrected_p():
    table = _two_columns()
    result = analyze_grouped(table, _config(annotation_format=AnnotationFormat.LETTERS))
    for cluster in result.grouped.within:
        different = cluster.pairs[0].p_value < 0.05
        assert (set(cluster.letters.values()) == {"a", "b"}) is different


def test_three_columns_keep_one_family_per_cluster():
    result = analyze_grouped(_table(), _config(comparisons=ComparisonMode.ALL_PAIRS))
    assert result.method == "Two-way ANOVA + Tukey"
    assert not any("one family" in row[1] for row in result.summary if row[0] == "Note")


def test_each_cluster_on_its_own_does_not_correct_across_clusters():
    table = _two_columns()
    result = analyze_grouped(table, _config(grouped_stats=GroupedStats.PER_CLUSTER))
    for name, frame in cluster_frames(table):
        alone = StatsEngine(PrismConfig()).analyze(frame)
        assert result.grouped.cluster(name).pairs[0].p_value == pytest.approx(alone.p_values[0])


def test_a_missing_value_keeps_paired_rows_together():
    # Row r of a cluster is one subject: a gap must not move the values
    # below it up, or a paired test would match different subjects.
    rng = np.random.default_rng(7)
    subject = rng.normal(10, 3, 6)
    table = grouped_frame(
        ["A"] * 6 + ["B"] * 6,
        pd.DataFrame({
            "Before": np.r_[subject, subject + 1],
            "After": np.r_[subject + 1 + rng.normal(0, 0.2, 6),
                           subject + 3 + rng.normal(0, 0.2, 6)],
        }),
        "Cell line",
    )
    table.loc[0, "Before"] = np.nan
    table.loc[5, "After"] = np.nan
    frame = cluster_frames(table)[0][1]
    assert np.isnan(frame.loc[0, "Before"]) and np.isnan(frame.loc[5, "After"])
    assert frame.loc[1, "Before"] == table.loc[1, "Before"]

    config = _config(grouped_stats=GroupedStats.PER_CLUSTER, paired=True)
    pair = analyze_grouped(table, config).grouped.cluster("A").pairs[0]
    from scipy import stats
    kept = table.iloc[1:5]
    expected = stats.ttest_rel(kept["Before"], kept["After"]).pvalue
    assert pair.p_value == pytest.approx(expected)

    # Swapped, a cluster is a series and its rows are still the replicates.
    turned = cluster_frames(swap_factors(table))[0][1]
    assert np.isnan(turned.loc[0, "A"]) and turned.loc[0, "B"] == table.loc[6, "Before"]


def test_each_cluster_on_its_own_is_the_one_way_analysis():
    table = _table()
    config = _config(grouped_stats=GroupedStats.PER_CLUSTER)
    result = analyze_grouped(table, config)
    grouped = result.grouped
    assert grouped.mode == "per_cluster"
    assert grouped.effects == [] and grouped.between == []
    for name, frame in cluster_frames(table):
        alone = StatsEngine(config).analyze(frame)
        assert [p.p_value for p in grouped.cluster(name).pairs] == alone.p_values
        assert grouped.cluster(name).summary == alone.summary
    assert "each on its own" in result.decision_path


def test_auto_analyses_wb_and_qpcr_targets_separately():
    assert resolve_mode(PrismConfig()) is GroupedStats.TWO_WAY
    assert resolve_mode(PrismConfig(experiment_preset=ExperimentPreset.WB)) is (
        GroupedStats.PER_CLUSTER
    )
    assert resolve_mode(
        PrismConfig(experiment_preset=ExperimentPreset.QPCR, grouped_stats=GroupedStats.TWO_WAY)
    ) is GroupedStats.TWO_WAY


def test_grouped_statistics_survive_the_artifact_round_trip():
    config = _config(annotation_format=AnnotationFormat.LETTERS, cluster_letters=True)
    result = analyze_grouped(_table(), config)
    restored = artifacts._stats_from_dict(artifacts._stats_to_dict(result))
    assert restored is not None
    assert isinstance(restored.grouped, GroupedResult)
    assert restored.grouped.to_dict() == result.grouped.to_dict()
    assert restored.grouped.anova_table().equals(result.grouped.anova_table())
    restored_config = artifacts._config_from_dict(artifacts._config_to_dict(config))
    assert restored_config.grouped_chart and restored_config.cluster_letters
    assert restored_config.grouped_stats is GroupedStats.AUTO


# ── The figure ────────────────────────────────────────────────────────


def _draw(config: PrismConfig, table: pd.DataFrame | None = None):
    table = _table() if table is None else table
    result = analyze_grouped(table, config)
    figure = PlotEngine(config).plot(table, result)
    return figure, figure.axes[0], result


def test_grouped_bars_stand_in_clusters_colored_by_series():
    figure, axes, _ = _draw(_config(show_points=False))
    bars = [p for p in axes.patches if p.get_width() > 0 and p.get_height() > 0]
    assert len(bars) == 9
    centers = [round(b.get_x() + b.get_width() / 2) for b in bars]
    assert centers == [0, 1, 2, 4, 5, 6, 8, 9, 10]  # a position left empty between clusters
    edges = [b.get_edgecolor() for b in bars]
    assert edges[0] == edges[3] == edges[6] and edges[0] != edges[1]
    assert [t.get_text() for t in axes.get_xticklabels()] == ["0 h", "6 h", "24 h"]
    assert list(axes.get_xticks()) == [1, 5, 9]
    assert [t.get_text() for t in axes.get_legend().get_texts()] == ["Control", "Low", "High"]
    # The legend is beside the plot and inside the canvas.
    figure.canvas.draw()
    box = axes.get_legend().get_window_extent()
    assert box.x0 >= axes.bbox.x1 and box.x1 <= figure.bbox.x1


def test_grouped_letters_are_drawn_over_each_bar_and_cluster():
    config = _config(annotation_format=AnnotationFormat.LETTERS, cluster_letters=True)
    _figure, axes, result = _draw(config)
    lower = [t for t in axes.texts if t.get_gid() == "significance_letters"]
    assert [t.get_text() for t in lower] == [
        result.grouped.cluster(c).letters[s]
        for c in result.grouped.clusters for s in result.grouped.series
    ]
    assert [round(t.get_position()[0]) for t in lower] == [0, 1, 2, 4, 5, 6, 8, 9, 10]
    upper = [t for t in axes.texts if t.get_gid() == "cluster_letters"]
    assert [t.get_text() for t in upper] == ["C", "B", "A"]
    assert [t.get_position()[0] for t in upper] == [1, 5, 9]
    lines = [line for line in axes.lines if line.get_gid() == "cluster_line"]
    assert len(lines) == 3
    for line, mark in zip(lines, upper, strict=True):
        cluster_lower = [t for t in lower if abs(t.get_position()[0] - mark.get_position()[0]) <= 1]
        assert line.get_ydata()[0] > max(t.get_position()[1] for t in cluster_lower)


def test_grouped_brackets_stay_inside_their_cluster():
    _figure, axes, result = _draw(_config(comparisons=ComparisonMode.ALL_PAIRS))
    brackets = [line for line in axes.lines if line.get_gid() == "significance_bracket"]
    assert len(brackets) == 9
    for line in brackets:
        left, right = min(line.get_xdata()), max(line.get_xdata())
        assert int(left + 0.5) // 4 == int(right + 0.5) // 4
    assert not [t for t in axes.texts if t.get_gid() == "cluster_letters"]


def test_hidden_ns_and_hidden_comparisons_apply_in_every_cluster():
    config = _config(comparisons=ComparisonMode.ALL_PAIRS, show_ns=False,
                     hidden_comparisons=[["Control", "High"]])
    _figure, axes, result = _draw(config)
    drawn = [line for line in axes.lines if line.get_gid() == "significance_bracket"]
    expected = sum(
        1 for cluster in result.grouped.within for pair in cluster.pairs
        if pair.p_value < 0.05 and {pair.group_a, pair.group_b} != {"Control", "High"}
    )
    assert len(drawn) == expected > 0


@pytest.mark.parametrize("chart", [ChartType.BOX, ChartType.VIOLIN])
def test_grouped_boxes_and_violins_draw(chart):
    figure, axes, _ = _draw(_config(chart_type=chart, annotation_format=AnnotationFormat.LETTERS))
    assert len([t for t in axes.texts if t.get_gid() == "significance_letters"]) == 9
    assert figure.get_size_inches()[0] > 3


def test_grouped_line_chart_is_refused():
    table = _table()
    config = _config(chart_type=ChartType.LINE)
    with pytest.raises(ValueError, match="bars, boxes or violins"):
        PlotEngine(config).plot(table, analyze_grouped(table, config))


def test_a_grouped_figure_leaves_the_engine_ready_for_the_next():
    config = _config()
    engine = PlotEngine(config)
    table = _table()
    engine.plot(table, analyze_grouped(table, config))
    assert engine._slot_series is None
    assert engine.look.bar_width == PlotEngine(PrismConfig()).look.bar_width
