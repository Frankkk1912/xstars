"""A labeled selection as one grouped chart: analysis, tables, API, rebuild."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

import xstars.api as api
from xstars import artifacts
from xstars.application import SelectionPayload
from xstars.application.analysis import (
    AnalysisResult,
    LabeledAnalysisResult,
    analyze_selection,
    first_column_as_labels,
    split_labels,
    uses_grouped_chart,
)
from xstars.artifacts import ArtifactIdentity, build_payload, load_artifact, rebuild_figure
from xstars.config import AnnotationFormat, ExperimentPreset, GroupedStats, PrismConfig
from xstars.last_run import describe, load_last_run, save_last_run


def _rows(header="Time") -> list[list]:
    rng = np.random.default_rng(2)
    rows: list[list] = [[header, "Control", "Low", "High"]]
    for label, means in (("0 h", [5, 5, 5]), ("6 h", [5, 7, 9]), ("24 h", [5, 9, 14])):
        for _ in range(4):
            rows.append([label] + [float(rng.normal(m, 0.8)) for m in means])
    return rows


def _numbered(rows: list[list], header="Day") -> list[list]:
    """The same table with numbers (0, 6, 24) for cluster names, as a sheet gives them."""
    return [[header, *rows[0][1:]]] + [
        [float(row[0].split()[0]), *row[1:]] for row in rows[1:]
    ]


def _wb_rows() -> list[list]:
    rng = np.random.default_rng(4)
    rows: list[list] = [["Protein", "Ctrl", "Drug A", "Drug B"]]
    for protein, means in (
        ("p-AKT", [1000, 1800, 2600]), ("p-ERK", [800, 820, 1500]),
        ("Bax", [500, 900, 400]), ("GAPDH", [3000, 3100, 2900]),
    ):
        for _ in range(4):
            rows.append([protein] + [float(rng.normal(m, m * 0.08)) for m in means])
    return rows


def _payload(rows: list[list]) -> SelectionPayload:
    return SelectionPayload(rows, f"A1:D{len(rows)}", "Data", workbook="demo.xlsx")


def _tables(result) -> list[list[list]]:
    return [table.values for table in result.writeback_plan.tables]


def test_the_grouped_chart_is_the_users_choice():
    labels = pd.Series(["a", "a", "b", "b"])
    assert uses_grouped_chart(labels, PrismConfig()) is False
    assert uses_grouped_chart(labels, PrismConfig(grouped_chart=True)) is True
    with pytest.raises(ValueError, match="needs a label column"):
        uses_grouped_chart(None, PrismConfig(grouped_chart=True))


def test_numbers_in_the_first_column_can_name_the_clusters():
    rows = _numbered(_rows())
    labels, frame = split_labels(rows)
    assert labels is None and list(frame.columns) == ["Day", "Control", "Low", "High"]
    names, values = first_column_as_labels(frame)
    assert list(dict.fromkeys(names)) == ["0", "6", "24"] and names.name == "Day"
    assert list(values.columns) == ["Control", "Low", "High"] and len(values) == 12

    config = PrismConfig(grouped_chart=True)
    numbered = analyze_selection(_payload(rows), config, output_start_cell="A20")
    named = analyze_selection(_payload(_rows("Day")), config, output_start_cell="A20")
    assert isinstance(numbered, AnalysisResult)
    grouped = numbered.stats_result.grouped
    assert grouped.cluster_factor == "Day" and grouped.clusters == ["0", "6", "24"]
    assert [e.p for e in grouped.effects] == [e.p for e in named.stats_result.grouped.effects]
    # Without the grouped chart the first column stays a group of values.
    plain = analyze_selection(_payload(rows), PrismConfig(), output_start_cell="A20")
    assert plain.stats_result.grouped is None
    assert "Day" in plain.transformed_data.columns

    result = api.analyze(rows, grouped_chart=True, plot=False)
    assert result.analyses[0].stats.grouped.clusters == ["0", "6", "24"]


def test_api_guesses_preset_defaults_after_reading_numbered_clusters():
    """Numbered targets get the reference and control a named table gets."""
    named = _wb_rows()
    named[0] = ["Lane", "A", "B", "C"]  # no control-like name: the first group is it
    numbers = dict(zip(dict.fromkeys(row[0] for row in named[1:]), (1.0, 2.0, 3.0, 4.0)))
    numbered = [named[0]] + [[numbers[row[0]], *row[1:]] for row in named[1:]]
    by_number = api.analyze(numbered, preset="wb", grouped_chart=True, plot=False)
    by_name = api.analyze(named, preset="wb", grouped_chart=True, plot=False)
    settings = by_number.analyses[0].settings
    assert settings.preset_has_reference and settings.preset_control_group == "A"
    grouped = by_number.analyses[0].stats.grouped
    assert grouped.mode == "per_cluster" and grouped.clusters == ["1", "2", "3"]
    assert [
        [pair.p_value for pair in item.pairs] for item in grouped.within
    ] == [
        [pair.p_value for pair in item.pairs]
        for item in by_name.analyses[0].stats.grouped.within
    ]


@pytest.mark.parametrize("change", ["measurements", "blank name", "two columns"])
def test_a_first_column_that_cannot_be_names_is_still_refused(change):
    rows = _numbered(_rows())
    if change == "measurements":  # every value once: a group of data, not names
        rows = [rows[0]] + [[i + 0.37, *row[1:]] for i, row in enumerate(rows[1:])]
    elif change == "blank name":
        rows[3][0] = None
    else:
        rows = [row[:2] for row in rows]
    _labels, frame = split_labels(rows)
    assert first_column_as_labels(frame)[0] is None
    with pytest.raises(ValueError, match="needs a label column"):
        api.analyze(rows, grouped_chart=True, plot=False)


def test_labeled_selection_without_a_preset_is_a_two_way_analysis():
    config = PrismConfig(grouped_chart=True, annotation_format=AnnotationFormat.LETTERS,
                         cluster_letters=True)
    result = analyze_selection(_payload(_rows()), config, output_start_cell="A15")
    assert isinstance(result, AnalysisResult)
    assert list(result.transformed_data.columns) == ["Time", "Control", "Low", "High"]
    assert result.stats_result.method == "Two-way ANOVA + Tukey"
    plan = result.writeback_plan
    assert [image.name for image in plan.images] == ["XSTARS_Plot_1"]
    assert plan.status_message.startswith("XSTARS: Auto: 3 × 3 → Two-way ANOVA")
    tables = _tables(result)
    titles = [table[0][0] for table in tables if len(table) == 1]
    assert titles == [
        "Two-way ANOVA", "Comparisons within each Time",
        "Comparisons between Time levels", "Letters",
    ]
    anova = tables[1]
    assert anova[0] == ["Source", "SS", "DF", "MS", "F", "p-value", "Partial eta squared"]
    assert [row[0] for row in anova[1:]] == ["Time", "Group", "Interaction", "Residual"]
    assert anova[4][4] is None  # the residual has no F
    within = tables[3]
    assert within[0][0] == "Time" and len(within) == 1 + 9
    letters = tables[7]
    assert letters[0] == ["Time", "Control", "Low", "High", "Time letter"]
    assert letters[3] == ["24 h", "c", "b", "a", "A"]
    summary = tables[8]
    assert summary[0] == ["Test", "Two-way ANOVA + Tukey"]
    # Titles sit on their tables; tables are one row apart and never overlap.
    cells = [int(table.start_cell[1:]) for table in plan.tables]
    assert cells == sorted(cells)
    for (start, table), following in zip(
        zip(cells, tables, strict=True), cells[1:], strict=False
    ):
        assert following == start + len(table) + (0 if len(table) == 1 else 1)


def test_the_label_header_names_the_factor_and_has_a_fallback():
    result = analyze_selection(
        _payload(_rows(header="Group")), PrismConfig(grouped_chart=True),
        output_start_cell="A15",
    )
    # "Group" already names the data columns
    assert result.stats_result.grouped.cluster_factor == "Row"


def test_swapped_grouped_chart_names_both_factors():
    config = PrismConfig(grouped_chart=True, swap_factors=True)
    result = analyze_selection(_payload(_rows()), config, output_start_cell="A15")
    grouped = result.stats_result.grouped
    assert grouped.clusters == ["Control", "Low", "High"]
    assert grouped.series == ["0 h", "6 h", "24 h"]
    assert [effect.source for effect in grouped.effects] == ["Group", "Time", "Interaction"]
    assert list(result.transformed_data.columns) == ["Group", "0 h", "6 h", "24 h"]


def test_wb_targets_become_clusters_each_analysed_on_its_own():
    config = PrismConfig(
        grouped_chart=True, experiment_preset=ExperimentPreset.WB, preset_has_reference=True,
        preset_control_group="Ctrl",
    )
    grouped = analyze_selection(_payload(_wb_rows()), config, output_start_cell="A20")
    assert isinstance(grouped, AnalysisResult)
    assert grouped.stats_result.grouped.mode == "per_cluster"
    assert grouped.stats_result.grouped.clusters == ["p-AKT", "p-ERK", "Bax"]
    assert grouped.render_config.y_label == "Fold Change"
    # The same numbers as one figure per target
    separate = analyze_selection(
        _payload(_wb_rows()), PrismConfig(
            experiment_preset=ExperimentPreset.WB, preset_has_reference=True,
            preset_control_group="Ctrl",
        ), output_start_cell="A20",
    )
    assert isinstance(separate, LabeledAnalysisResult)
    for target in separate.target_results:
        cluster = grouped.stats_result.grouped.cluster(target.name)
        assert [p.p_value for p in cluster.pairs] == target.stats_result.p_values
        shown = grouped.transformed_data
        part = shown[shown["Protein"] == target.name].drop(columns="Protein")
        assert np.allclose(part.to_numpy(), target.transformed_data.to_numpy())
    tables = _tables(grouped)
    assert tables[0] == [["Processed Data"]]  # fold changes, as the preset writes them
    assert [t[0][0] for t in tables if t[0][0] in ("p-AKT", "p-ERK", "Bax") and len(t) > 1] == [
        "p-AKT", "p-ERK", "Bax",
    ]


def test_qpcr_grouped_chart_tests_on_the_log_scale_and_draws_fold_change():
    rng = np.random.default_rng(6)
    rows: list[list] = [["Gene", "Ctrl", "Drug A", "Drug B"]]
    for gene, means in (("IL6", [28, 26, 24]), ("TNF", [27, 27, 25]), ("ACTB", [18, 18, 18])):
        for _ in range(3):
            rows.append([gene] + [float(rng.normal(m, 0.25)) for m in means])
    settings = dict(experiment_preset=ExperimentPreset.QPCR, preset_has_reference=True,
                    preset_control_group="Ctrl", preset_input_format="raw_ct")
    payload = SelectionPayload(rows, "A1:D10", "Data")
    grouped = analyze_selection(
        payload, PrismConfig(grouped_chart=True, **settings), output_start_cell="A12"
    )
    separate = analyze_selection(payload, PrismConfig(**settings), output_start_cell="A12")
    for target in separate.target_results:
        cluster = grouped.stats_result.grouped.cluster(target.name)
        assert [p.p_value for p in cluster.pairs] == target.stats_result.p_values
    assert float(grouped.transformed_data.iloc[:3, 1].mean()) == pytest.approx(1.0, abs=0.2)
    within = next(t for t in _tables(grouped) if t[0][:2] == ["Gene", "Group A"])
    assert "p-value(−ΔΔCt)" in within[0]


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"experiment_preset": ExperimentPreset.CCK8}, "without a preset and with the WB"),
        ({"experiment_preset": ExperimentPreset.WB, "preset_has_reference": False},
         "Has reference protein"),
    ],
)
def test_presets_a_grouped_chart_cannot_follow_are_refused(settings, message):
    rows = _rows(header="Sample")
    with pytest.raises(ValueError, match=message):
        analyze_selection(
            _payload(rows), PrismConfig(grouped_chart=True, **settings),
            output_start_cell="A15",
        )


def test_api_returns_the_grouped_analysis():
    result = api.analyze(_rows(), grouped_chart=True, cluster_letters=True)
    assert not result.labeled and len(result.analyses) == 1
    assert result.stats.grouped.mode == "two_way"
    assert list(result.stats_table.columns)[0] == "Time"
    assert result.figure is not None
    record = result.analyses[0].provenance
    assert record["layout"] == "grouped"
    assert record["grouped_stats"] == "two_way"
    assert record["cluster_factor"] == "Time"
    assert record["test"] == "Two-way ANOVA + Dunnett"
    quiet = api.analyze(_rows(), grouped_chart=True, plot=False)
    assert quiet.figure is None
    assert quiet.stats.grouped.to_dict() == api.analyze(
        _rows(), grouped_chart=True
    ).stats.grouped.to_dict()


def test_api_grouped_wb_and_explicit_two_way():
    each = api.analyze(_wb_rows(), preset="wb", grouped_chart=True)
    assert each.stats.grouped.mode == "per_cluster"
    pooled = api.analyze(_wb_rows(), preset="wb", grouped_chart=True, grouped_stats="two_way")
    assert pooled.stats.grouped.mode == "two_way"
    assert pooled.settings.grouped_stats is GroupedStats.TWO_WAY


def test_saved_grouped_figure_keeps_its_fingerprint_and_record(tmp_path):
    result = api.analyze(_rows(), grouped_chart=True, annotation_format="letters")
    path = tmp_path / "grouped.png"
    api.save_figure(result.figure, str(path))
    info = api.read_figure(str(path))
    assert info.fingerprint == result.fingerprint == api.fingerprint(_rows())
    assert info.provenance["layout"] == "grouped"


def test_a_grouped_figure_is_rebuilt_from_its_stored_payload(tmp_path):
    config = PrismConfig(grouped_chart=True, annotation_format=AnnotationFormat.LETTERS,
                         cluster_letters=True)
    result = analyze_selection(_payload(_rows()), config, output_start_cell="A15")
    identity = ArtifactIdentity(workbook="path:/tmp/demo.xlsx", sheet="Data",
                                picture="XSTARS_Plot_1")
    payload = build_payload(
        identity, result.transformed_data, result.render_config, result.stats_result
    )
    artifacts.save_artifact(payload, root=tmp_path)
    restored = load_artifact(identity, root=tmp_path)
    assert list(restored.dataframe.iloc[:, 0]) == list(result.transformed_data.iloc[:, 0])
    figure = rebuild_figure(restored)

    def marks(fig):
        return sorted(
            (t.get_gid(), t.get_text(), round(t.get_position()[0], 3))
            for t in fig.axes[0].texts if t.get_gid()
        )

    assert marks(figure) == marks(result.figure)
    assert np.allclose(figure.get_size_inches(), result.figure.get_size_inches())


def test_quick_run_repeats_a_grouped_chart(tmp_path):
    path = tmp_path / "last_run.json"
    config = PrismConfig(grouped_chart=True, grouped_stats=GroupedStats.TWO_WAY,
                         cluster_letters=True)
    save_last_run(config, ["Control", "Low", "High"], True, path)
    last = load_last_run(path)
    assert last is not None
    assert last.config.grouped_chart and last.config.cluster_letters
    assert last.config.grouped_stats is GroupedStats.TWO_WAY
    assert "grouped chart" in describe(last.config)


def test_grouped_settings_are_not_saved_as_defaults(tmp_path):
    path = tmp_path / "settings.json"
    PrismConfig(grouped_chart=True, swap_factors=True, cluster_letters=True,
                grouped_stats=GroupedStats.PER_CLUSTER).save(path)
    loaded = PrismConfig.load(path)
    assert not loaded.grouped_chart and not loaded.swap_factors and not loaded.cluster_letters
    assert loaded.grouped_stats is GroupedStats.AUTO


@pytest.mark.parametrize("numbers", [False, True])
def test_run_analysis_sends_a_grouped_chart_to_the_grouped_analysis(numbers):
    pytest.importorskip("xlwings")
    pytest.importorskip("tkinter")
    from importlib import import_module
    from unittest import mock

    main = import_module("xstars.main")
    rows = _rows()
    labels = pd.Series([row[0] for row in rows[1:]], name="Time")
    frame = pd.DataFrame([row[1:] for row in rows[1:]], columns=rows[0][1:])
    if numbers:  # what Excel reads when the first column holds numbers
        rows = _numbered(rows, "Time")
        labels, frame = None, pd.DataFrame(rows[1:], columns=rows[0])
    config = PrismConfig(grouped_chart=True)
    selection = mock.Mock(row=1, column=1)
    handler = mock.Mock(_selection_ref=selection)
    sheet, book = mock.Mock(), mock.Mock()
    chosen = (config, handler, labels, frame, sheet, selection)
    with mock.patch.object(main, "_analysis_settings", return_value=chosen), \
            mock.patch.object(main, "_selection_output_row", return_value=15), \
            mock.patch.object(main, "_next_plot_name", return_value="XSTARS_Plot_1"), \
            mock.patch.object(main, "_execute_analysis_writeback", return_value=[]) as write, \
            mock.patch.object(main, "_register_writeback_artifacts") as register, \
            mock.patch.object(main, "_run_wb_labeled") as per_target, \
            mock.patch.object(main._application_analysis, "analyze_dataframe") as plain:
        main._run_impl(book)
    per_target.assert_not_called()
    plain.assert_not_called()
    result = write.call_args.args[2]
    assert result.stats_result.grouped.mode == "two_way"
    assert result.writeback_plan.tables[0].start_cell == "A27"
    assert result.writeback_plan.tables[0].values == [["Two-way ANOVA"]]
    register.assert_called_once()
