"""IF/IHC SuperPlot: n is biological replicates."""

from __future__ import annotations

import pandas as pd
import pytest

from xstars import api
from xstars.config import ANALYSIS_VERSION, ExperimentPreset, SuperplotTest
from xstars.fingerprint import fingerprint
from xstars.superplot import NESTED_HINT, parse_table
from xstars.tools.reshape import LongLayout, long_to_wide, superplot_wide_to_long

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
PAIRED = [
    ["Before", "Before", "Before", "After", "After", "After"],
    ["M1", "M2", "M3", "M1", "M2", "M3"],
    [10.0, 11.0, 12.0, 7.0, 8.0, 9.0],
    [10.4, 11.2, 12.2, 7.2, 7.8, 8.8],
]
UNEQUAL = [
    ["Control", "Control", "Control", "Drug", "Drug", "Drug"],
    ["C1", "C2", "C3", "D1", "D2", "D3"],
    [10.0, 12.0, 11.0, 6.0, 7.0, 6.5],
    [10.2, 12.1, 11.1, 6.1, None, 6.6],
    [10.1, None, 11.2, 6.2, None, None],
    [9.9, None, None, None, None, None],
]


def means_table(wide):
    parsed = parse_table(wide)
    return pd.DataFrame({
        group: [item.aggregate(api.make_settings().preset_tech_aggregate)
                for item in parsed.replicates[group]]
        for group in parsed.groups
    })


def test_analysis_version_stays_1_8():
    assert ANALYSIS_VERSION == "1.8"
    assert api.ANALYSIS_VERSION == "1.8"
    assert "superplot" in api.PRESETS


def test_wide_and_long_give_the_same_biological_means():
    wide = api.analyze(WIDE, "superplot", plot=False)
    long = api.analyze(LONG, "superplot", plot=False)
    pd.testing.assert_frame_equal(
        wide.data.reset_index(drop=True),
        long.data.reset_index(drop=True),
        check_names=True,
    )
    assert list(wide.data.columns) == ["Control", "Drug"]
    assert wide.data["Control"].notna().sum() == 3
    assert wide.stats.pairs[0].p_value == long.stats.pairs[0].p_value


def test_default_matches_testing_the_biological_means():
    result = api.analyze(LONG, "superplot", plot=False)
    expected = api.analyze(means_table(LONG), "none", plot=False)
    assert result.stats.method == expected.stats.method
    assert result.stats.pairs[0].p_value == pytest.approx(expected.stats.pairs[0].p_value)
    assert result.data["Control"].tolist() == pytest.approx(expected.data["Control"].tolist())


def test_technical_rows_are_not_n():
    averaged = api.analyze(LONG, "superplot", plot=False)
    raw_wide = [
        ["Control", "Drug"],
        [12.1, 8.4], [11.8, 8.1], [13.0, 8.8],
        [12.7, 8.5], [11.4, 7.9], [11.6, 8.2],
    ]
    inflated = api.analyze(raw_wide, "none", plot=False)
    assert averaged.stats.pairs[0].p_value != pytest.approx(inflated.stats.pairs[0].p_value)
    assert averaged.data["Control"].notna().sum() == 3
    assert inflated.data["Control"].notna().sum() == 6


def test_long_table_is_not_rewritten():
    rows = [list(row) for row in LONG]
    api.analyze(rows, "superplot", plot=False)
    assert rows == LONG


def test_fingerprint_is_the_original_table():
    result = api.analyze(WIDE, "superplot", plot=False)
    assert result.fingerprint == fingerprint(WIDE)
    assert result.settings.data_sha256 == fingerprint(WIDE)


def test_missing_bio_id_is_refused():
    bad = [
        ["Group", "Bio", "Value"],
        ["Control", "C1", 1.0],
        ["Control", "", 1.1],
        ["Drug", "D1", 2.0],
        ["Drug", "D2", 2.1],
    ]
    with pytest.raises(ValueError, match="biological replicate"):
        api.analyze(bad, "superplot", plot=False)


def test_unequal_or_missing_warns_and_does_not_switch():
    result = api.analyze(UNEQUAL, "superplot", plot=False)
    assert result.settings.preset_superplot_test is SuperplotTest.MEANS
    assert any(NESTED_HINT in cell for row in result.analyses[0].summary for cell in row)
    nested = api.analyze(UNEQUAL, "superplot", plot=False, preset_superplot_test="nested")
    assert nested.stats.method == "Nested t-test"
    assert nested.stats.pairs[0].p_value != pytest.approx(result.stats.pairs[0].p_value)


def test_equal_technical_n_nested_matches_means_path():
    means = api.analyze(LONG, "superplot", plot=False)
    nested = api.analyze(LONG, "superplot", plot=False, preset_superplot_test="nested")
    assert nested.stats.pairs[0].p_value == pytest.approx(means.stats.pairs[0].p_value, rel=1e-6)


def test_paired_uses_biological_replicate_ids():
    result = api.analyze(PAIRED, "superplot", plot=False, paired=True)
    assert "Paired" in result.stats.method or "paired" in result.stats.method.lower()
    assert result.stats.paired_rows == 3


def test_three_groups_anova_on_biological_means():
    table = [
        ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
        ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"],
        [1.0, 1.2, 1.1, 2.0, 2.2, 2.1, 3.0, 3.1, 3.2],
        [1.1, 1.3, 1.0, 2.1, 2.0, 2.2, 3.2, 2.9, 3.0],
    ]
    result = api.analyze(table, "superplot", plot=False)
    expected = api.analyze(means_table(table), "none", plot=False)
    assert result.stats.omnibus_p == pytest.approx(expected.stats.omnibus_p)
    assert result.data.shape[1] == 3


def test_figure_draws_technical_and_biological_points():
    result = api.analyze(LONG, "superplot", plot=True)
    assert result.figure is not None
    provenance = result.analyses[0].provenance
    assert provenance["preset"] == "superplot"
    assert provenance["n_unit"] == "biological"
    assert provenance["tech_aggregate"] == "mean"
    assert provenance["fingerprint_rule"] == "xstars-fp-1"
    ax = result.figure.axes[0]
    # 12 technical + 6 biological means
    n_points = sum(
        len(col.get_offsets())
        for col in ax.collections
        if hasattr(col, "get_sizes")
    )
    assert n_points == 18


def test_transform_adds_biological_replicate_layer():
    wide = long_to_wide(LONG, LongLayout(groups=0, values=3, bio=1, tech=2))
    assert wide[0][:2] == ["Control", "Control"]
    assert wide[1][:2] == ["C1", "C2"]
    long = superplot_wide_to_long(wide)
    assert long[0] == ["Group", "Bio", "Value"]
    assert ["Control", "C1", 12.1] in long


def test_migration_default_unchanged_and_sample_option():
    counts = [
        ["Control", "siRNA"],
        [180, 90],
        [200, 100],
        [220, 110],
    ]
    default = api.analyze(counts, "migration", plot=False)
    again = api.analyze(counts, "migration", plot=False, preset_aggregate_by_sample=False)
    assert default.stats.pairs[0].p_value == again.stats.pairs[0].p_value
    nested = [
        ["Control", "Control", "Control", "siRNA", "siRNA", "siRNA"],
        ["S1", "S2", "S3", "T1", "T2", "T3"],
        [180, 200, 220, 90, 100, 110],
        [190, 210, 230, 95, 105, 115],
    ]
    by_sample = api.analyze(
        nested, "migration", plot=False, preset_aggregate_by_sample=True,
    )
    assert by_sample.data["Control"].notna().sum() == 3
    assert by_sample.settings.experiment_preset is ExperimentPreset.MIGRATION


def test_already_averaged_table_is_not_guessed_as_superplot():
    plain = api.analyze([["Control", "Drug"], [1.0, 2.0], [1.1, 2.1], [0.9, 1.8]], plot=False)
    assert plain.preset == "none"
    assert plain.data["Control"].notna().sum() == 3


THREE = [
    ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
    ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"],
    [1.0, 1.2, 1.1, 2.0, 2.2, 2.1, 3.0, 3.1, 3.2],
    [1.1, 1.3, 1.0, 2.1, 2.0, 2.2, 3.2, 2.9, 3.0],
]


def test_nested_anova_tukey_uses_technical_measurement_scale():
    nested = api.analyze(THREE, "superplot", plot=False, preset_superplot_test="nested")
    means = api.analyze(means_table(THREE), "none", plot=False)
    assert nested.stats.method == "Nested ANOVA + Tukey"
    assert nested.stats.pairs[0].p_value == pytest.approx(means.stats.pairs[0].p_value, rel=1e-6)


def test_nested_control_comparisons_are_dunnett_and_honour_posthoc():
    dunnett = api.analyze(
        THREE, "superplot", plot=False, preset_superplot_test="nested",
        comparisons="vs_control", control_group="A",
    )
    assert dunnett.stats.method == "Nested ANOVA + Dunnett"
    assert all(pair.test_name == "Dunnett (nested)" for pair in dunnett.stats.pairs)
    bonferroni = api.analyze(
        THREE, "superplot", plot=False, preset_superplot_test="nested",
        comparisons="vs_control", control_group="A", posthoc="bonferroni",
    )
    assert bonferroni.stats.method == "Nested ANOVA + Bonferroni"
    assert all("Bonferroni" in pair.test_name for pair in bonferroni.stats.pairs)
    assert bonferroni.stats.pairs[0].p_value != pytest.approx(dunnett.stats.pairs[0].p_value)


def test_migration_sample_averaging_methods_text():
    from xstars.methods_text import methods_paragraph

    nested = [
        ["Control", "Control", "Control", "siRNA", "siRNA", "siRNA"],
        ["S1", "S2", "S3", "T1", "T2", "T3"],
        [180, 200, 220, 90, 100, 110],
        [190, 210, 230, 95, 105, 115],
    ]
    result = api.analyze(
        nested, "migration", plot=False, preset_aggregate_by_sample=True,
    )
    text = methods_paragraph(result.analyses[0])
    assert "sample ID" in text
    assert "n is the number of samples" in text
    nested = api.analyze(
        nested, "migration", plot=False, preset_aggregate_by_sample=True,
        preset_superplot_test="nested",
    )
    nested_text = methods_paragraph(nested.analyses[0])
    assert "nested model" in nested_text
    assert "reduced to the mean" not in nested_text
    assert "n is the number of samples" in nested_text


def test_missing_named_column_is_not_treated_as_wide():
    with pytest.raises(ValueError, match="not in the table"):
        api.analyze(LONG, "superplot", plot=False, preset_bio_column="Animal")


def test_paired_figure_omits_unmatched_biological_replicates():
    table = [
        ["Before", "Before", "Before", "Before", "After", "After", "After"],
        ["M1", "M2", "M3", "M4", "M1", "M2", "M3"],
        [10.0, 11.0, 12.0, 13.0, 7.0, 8.0, 9.0],
        [10.4, 11.2, 12.2, 13.2, 7.2, 7.8, 8.8],
    ]
    result = api.analyze(table, "superplot", plot=True, paired=True)
    assert result.stats.paired_rows == 3
    n_points = sum(
        len(col.get_offsets())
        for col in result.figure.axes[0].collections
        if hasattr(col, "get_sizes")
    )
    # M4 is excluded: 12 technical points + 6 biological means
    assert n_points == 18


def test_paired_missing_warning_ignores_excluded_replicates():
    from xstars.superplot import NESTED_HINT

    table = [
        ["Before", "Before", "Before", "Before", "After", "After", "After"],
        ["M1", "M2", "M3", "M4", "M1", "M2", "M3"],
        [10.0, 11.0, 12.0, 13.0, 7.0, 8.0, 9.0],
        [10.4, 11.2, 12.2, None, 7.2, 7.8, 8.8],
    ]
    result = api.analyze(table, "superplot", plot=False, paired=True)
    notes = [cell for row in result.analyses[0].summary for cell in row]
    assert NESTED_HINT not in notes
    assert result.stats.paired_rows == 3


def test_paired_missing_uses_blanks_on_kept_replicates_only():
    from xstars.superplot import NESTED_HINT

    # Equal filled counts hide a blank on each kept ID if missing is inferred
    # from counts. The Nested hint must still appear.
    equal_with_blanks = [
        ["Before", "Before", "Before", "After", "After", "After"],
        ["M1", "M2", "M3", "M1", "M2", "M3"],
        [10.0, 11.0, 12.0, 7.0, 8.0, 9.0],
        [None, None, None, 7.2, 8.2, 9.2],
        [10.4, 11.2, 12.2, None, None, None],
    ]
    warned = api.analyze(equal_with_blanks, "superplot", plot=False, paired=True)
    notes = [cell for row in warned.analyses[0].summary for cell in row]
    assert NESTED_HINT in notes

    # Unequal filled counts on kept IDs, blank only on the excluded ID.
    # A long table avoids trailing blanks that a short wide column would add.
    unequal_kept = [
        ["Group", "Bio", "Value"],
        ["Before", "M1", 10.0], ["Before", "M1", 10.4], ["Before", "M1", 10.2],
        ["Before", "M2", 11.0], ["Before", "M2", 11.2],
        ["Before", "M3", 12.0], ["Before", "M3", 12.2], ["Before", "M3", 12.1],
        ["Before", "M4", 13.0], ["Before", "M4", None],
        ["After", "M1", 7.0], ["After", "M1", 7.2], ["After", "M1", 7.1],
        ["After", "M2", 8.0], ["After", "M2", 8.2],
        ["After", "M3", 9.0], ["After", "M3", 9.2], ["After", "M3", 9.1],
    ]
    quiet = api.analyze(unequal_kept, "superplot", plot=False, paired=True)
    quiet_notes = [cell for row in quiet.analyses[0].summary for cell in row]
    assert NESTED_HINT not in quiet_notes


def test_blank_long_rows_do_not_register_groups_or_replicates():
    leading = [
        ["Group", "Bio", "Value"],
        ["Drug", "D1", None],
        ["Control", "C1", 12.1],
        ["Control", "C1", 11.8],
        ["Control", "C2", 13.0],
        ["Control", "C2", 12.7],
        ["Control", "C3", 11.4],
        ["Control", "C3", 11.6],
        ["Drug", "D1", 8.4],
        ["Drug", "D1", 8.1],
        ["Drug", "D2", 8.8],
        ["Drug", "D2", 8.5],
        ["Drug", "D3", 7.9],
        ["Drug", "D3", 8.2],
        ["BlankOnly", "Z1", None],
    ]
    parsed = parse_table(leading)
    assert parsed.groups == ["Control", "Drug"]
    assert parsed.bio_ids("Drug") == ["D1", "D2", "D3"]
    result = api.analyze(leading, "superplot", plot=False)
    assert list(result.data.columns) == ["Control", "Drug"]
    assert result.data["Drug"].notna().sum() == 3


def test_empty_trailing_wide_row_does_not_suggest_nested():
    table = [
        ["Before", "Before", "Before", "After", "After", "After"],
        ["M1", "M2", "M3", "M1", "M2", "M3"],
        [10.0, 11.0, 12.0, 7.0, 8.0, 9.0],
        [10.4, 11.2, 12.2, 7.2, 7.8, 8.8],
        [None, None, None, None, None, None],
    ]
    result = api.analyze(table, "superplot", plot=False, paired=True)
    notes = [cell for row in result.analyses[0].summary for cell in row]
    assert NESTED_HINT not in notes
    parsed = parse_table(table)
    assert parsed.missing is False
    assert all(item.n_blank == 0 for group in parsed.groups for item in parsed.replicates[group])


def test_migration_sample_averaging_names_samples_and_keeps_the_minimum():
    two_samples = [
        ["Control", "Control", "siRNA", "siRNA"],
        ["S1", "S2", "T1", "T2"],
        [180, 200, 90, 100],
        [190, 210, 95, 105],
    ]
    with pytest.raises(ValueError, match="at least 3 samples"):
        api.analyze(
            two_samples, "migration", plot=False, preset_aggregate_by_sample=True,
        )
    with pytest.raises(ValueError, match="minimum 3"):
        api.analyze(
            [["Control", "siRNA"], [180, 90], [200, 100]],
            "migration",
            plot=False,
        )
    result = api.analyze(
        [
            ["Control", "Control", "Control", "siRNA", "siRNA", "siRNA"],
            ["S1", "S2", "S3", "T1", "T2", "T3"],
            [180, 200, 220, 90, 100, 110],
            [190, 210, 230, 95, 105, 115],
        ],
        "migration",
        plot=False,
        preset_aggregate_by_sample=True,
    )
    notes = [cell for row in result.analyses[0].summary for cell in row]
    assert any("n is the number of samples" in str(cell) for cell in notes)
    assert not any("biological replicate" in str(cell) for cell in notes)


def test_migration_sample_parse_errors_name_samples():
    missing = [
        ["Control", "Control", "Control", "siRNA", "siRNA", "siRNA"],
        ["S1", "S2", "", "T1", "T2", "T3"],
        [180, 200, 220, 90, 100, 110],
    ]
    duplicated = [
        ["Control", "Control", "Control", "siRNA", "siRNA", "siRNA"],
        ["S1", "S1", "S3", "T1", "T2", "T3"],
        [180, 200, 220, 90, 100, 110],
    ]
    non_numeric = [
        ["Control", "Control", "Control", "siRNA", "siRNA", "siRNA"],
        ["S1", "S2", "S3", "T1", "T2", "T3"],
        [180, "nope", 220, 90, 100, 110],
    ]
    for table, pattern in (
        (missing, "no sample ID"),
        (duplicated, "Sample 'S1' appears twice"),
        (non_numeric, "sample S2"),
    ):
        with pytest.raises(ValueError, match=pattern) as caught:
            api.analyze(
                table, "migration", plot=False, preset_aggregate_by_sample=True,
            )
        assert "biological replicate" not in str(caught.value)

    with pytest.raises(ValueError, match="Biological replicate 'C1' appears twice"):
        api.analyze(
            [
                ["Control", "Control", "Control", "Drug", "Drug", "Drug"],
                ["C1", "C1", "C3", "D1", "D2", "D3"],
                [12.1, 13.0, 11.4, 8.4, 8.8, 7.9],
            ],
            "superplot",
            plot=False,
        )


def test_two_biological_replicates_are_refused():
    table = [
        ["Control", "Control", "Drug", "Drug"],
        ["C1", "C2", "D1", "D2"],
        [12.1, 13.0, 8.4, 8.8],
        [11.8, 12.7, 8.1, 8.5],
    ]
    with pytest.raises(ValueError, match="at least 3 biological replicates"):
        api.analyze(table, "superplot", plot=False)


def test_group_mean_bars_are_on_by_default_and_can_be_turned_off():
    assert api.make_settings().preset_superplot_bars is True
    default = api.analyze(LONG, "superplot", plot=True)
    assert default.settings.preset_superplot_bars is True
    assert len(default.figure.axes[0].patches) == 2
    n_points = sum(
        len(col.get_offsets())
        for col in default.figure.axes[0].collections
        if hasattr(col, "get_sizes")
    )
    assert n_points == 18
    plain = api.analyze(LONG, "superplot", plot=True, preset_superplot_bars=False)
    assert plain.settings.preset_superplot_bars is False
    assert len(plain.figure.axes[0].patches) == 0
    n_plain = sum(
        len(col.get_offsets())
        for col in plain.figure.axes[0].collections
        if hasattr(col, "get_sizes")
    )
    assert n_plain == 18


def test_saved_superplot_figure_rebuilds(tmp_path):
    from xstars.artifacts import (
        ArtifactIdentity,
        build_payload,
        load_artifact,
        rebuild_figure,
        save_artifact,
    )
    from xstars.superplot import SuperplotTable

    result = api.analyze(LONG, "superplot", plot=True)
    identity = ArtifactIdentity(
        workbook="path:/tmp/superplot.xlsx", sheet="IF", picture="XSTARS_Plot_1",
    )
    save_artifact(
        build_payload(identity, result.data, result.settings, result.stats),
        tmp_path,
    )
    loaded = load_artifact(identity, tmp_path)
    assert isinstance(loaded.config.superplot_data, SuperplotTable)
    figure = rebuild_figure(loaded)
    n_points = sum(
        len(col.get_offsets())
        for col in figure.axes[0].collections
        if hasattr(col, "get_sizes")
    )
    assert n_points == 18
