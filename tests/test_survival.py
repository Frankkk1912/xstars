"""Kaplan–Meier survival core: tables, curves, tests, medians, figures."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pandas as pd
import pytest
from scipy import stats as scipy_stats

from xstars.api import analyze, analyze_survival, fingerprint, read_figure, save_figure, verify_figure
from xstars.config import ANALYSIS_VERSION
from xstars.survival import (
    COX_UNSUPPORTED,
    HAZARD_RATIO_LIMITS,
    analyze_table,
    kaplan_meier,
    read_survival_table,
)

TWO_GROUP = [
    ["Time", "Event", "Group"],
    [6, 1, "Drug"], [7, 0, "Drug"], [10, 1, "Drug"], [15, 1, "Drug"], [19, 0, "Drug"], [25, 1, "Drug"],
    [4, 1, "Control"], [5, 1, "Control"], [9, 0, "Control"], [12, 1, "Control"],
    [13, 1, "Control"], [18, 0, "Control"],
]

PRISM_WIDE = [
    ["Time", "Drug", "Control"],
    [6, 1, None], [7, 0, None], [10, 1, None], [15, 1, None], [19, 0, None], [25, 1, None],
    [4, None, 1], [5, None, 1], [9, None, 0], [12, None, 1], [13, None, 1], [18, None, 0],
]

THREE_SIG = [["Time", "Event", "Group"]] + (
    [[t, 1, "A"] for t in (30, 32, 35, 40, 42, 45)]
    + [[t, 1, "B"] for t in (8, 9, 10, 11, 12, 14)]
    + [[t, 1, "C"] for t in (18, 20, 21, 22, 24, 25)]
)

THREE_NS = [
    ["Time", "Event", "Group"],
    [6, 1, "A"], [7, 0, "A"], [10, 1, "A"], [15, 1, "A"], [19, 0, "A"], [25, 1, "A"],
    [4, 1, "B"], [5, 1, "B"], [9, 0, "B"], [12, 1, "B"], [13, 1, "B"], [18, 0, "B"],
    [8, 1, "C"], [11, 0, "C"], [14, 1, "C"], [16, 1, "C"], [21, 0, "C"], [22, 1, "C"],
]


def test_long_and_prism_tables_read_the_same_subjects():
    long = read_survival_table(TWO_GROUP)
    wide = read_survival_table(PRISM_WIDE)
    assert long.layout == "long"
    assert wide.layout == "prism"
    left = sorted((row.time, row.event, row.group) for row in long.rows)
    right = sorted((row.time, row.event, row.group) for row in wide.rows)
    assert left == right
    a = analyze_table(long)
    b = analyze_table(wide)
    assert a.chi_square == pytest.approx(b.chi_square)
    assert a.p_value == pytest.approx(b.p_value)


def test_v1_column_names_days_group_event_are_read():
    rows = [["group", "days", "event"]] + [[row[2], row[0], row[1]] for row in TWO_GROUP[1:]]
    table = read_survival_table(rows)
    assert table.layout == "long"
    assert {row.group for row in table.rows} == {"Drug", "Control"}


def test_time_zero_is_refused_and_named():
    rows = [TWO_GROUP[0], [0, 1, "Drug"], *TWO_GROUP[2:]]
    with pytest.raises(ValueError, match="row 2"):
        read_survival_table(rows)


def test_empty_time_and_bad_event_name_the_row():
    with pytest.raises(ValueError, match="row 3"):
        read_survival_table([TWO_GROUP[0], TWO_GROUP[1], [None, 1, "Drug"], *TWO_GROUP[3:]])
    with pytest.raises(ValueError, match="row 2"):
        read_survival_table([TWO_GROUP[0], [6, 2, "Drug"], *TWO_GROUP[2:]])


def test_prism_row_in_two_groups_is_refused():
    rows = [PRISM_WIDE[0], [6, 1, 0], *PRISM_WIDE[2:]]
    with pytest.raises(ValueError, match="row 2"):
        read_survival_table(rows)


def test_other_event_codes_must_be_specified():
    rows = [["Time", "Event", "Group"]] + [
        [row[0], 2 if row[1] == 1 else 1, row[2]] for row in TWO_GROUP[1:]
    ]
    with pytest.raises(ValueError, match="Event code"):
        read_survival_table(rows)
    table = read_survival_table(rows, event_code=2, censor_code=1)
    assert sum(row.event for row in table.rows) == sum(row[1] == 1 for row in TWO_GROUP[1:])


def test_minimum_group_size_and_events():
    small = [["Time", "Event", "Group"], [1, 1, "A"], [2, 1, "A"], [3, 1, "B"], [4, 1, "B"], [5, 1, "B"]]
    with pytest.raises(ValueError, match="Group 'A'"):
        read_survival_table(small)
    no_event = [["Time", "Event", "Group"]] + [[i, 0, "A"] for i in range(1, 4)] + [
        [i, 0, "B"] for i in range(4, 7)
    ]
    with pytest.raises(ValueError, match="at least one event"):
        read_survival_table(no_event)


def test_default_test_is_logrank_and_gehan_only_when_chosen():
    table = read_survival_table(TWO_GROUP)
    default = analyze_table(table)
    chosen = analyze_table(table, test="gehan_breslow_wilcoxon")
    assert default.test == "logrank"
    assert default.method == "Log-rank"
    assert chosen.test == "gehan_breslow_wilcoxon"
    assert chosen.chi_square != pytest.approx(default.chi_square)
    result = analyze_survival(TWO_GROUP, plot=False)
    assert result.stats.test == "logrank"
    chosen_api = analyze_survival(TWO_GROUP, plot=False, survival_test="gehan_breslow_wilcoxon")
    assert chosen_api.stats.test == "gehan_breslow_wilcoxon"


def test_three_groups_pairwise_only_after_significant_overall():
    quiet = analyze_table(read_survival_table(THREE_NS))
    assert quiet.p_value > 0.05
    assert quiet.pairs == []
    loud = analyze_table(read_survival_table(THREE_SIG))
    assert loud.p_value < 0.05
    assert len(loud.pairs) == 3
    assert all("Holm" in pair.test_name for pair in loud.pairs)
    bonf = analyze_table(read_survival_table(THREE_SIG), pairwise="bonferroni")
    assert all("Bonferroni" in pair.test_name for pair in bonf.pairs)
    assert loud.hazard_ratios is None
    assert bonf.hazard_ratios is None


def test_zero_event_group_leaves_hazard_ratio_undefined():
    rows = [
        ["Time", "Event", "Group"],
        [4, 1, "A"], [5, 1, "A"], [6, 1, "A"],
        [10, 0, "B"], [11, 0, "B"], [12, 0, "B"],
    ]
    result = analyze_table(read_survival_table(rows))
    hr = result.hazard_ratios
    assert hr is not None
    assert not math.isfinite(hr["logrank_hr"])
    assert not math.isfinite(hr["mantel_haenszel_hr"])
    assert any("0 events" in note and "undefined" in note.lower() for note in result.notes)
    assert math.isfinite(result.p_value)
    # Same table with the zero-event group listed first.
    swapped = [
        ["Time", "Event", "Group"],
        [10, 0, "B"], [11, 0, "B"], [12, 0, "B"],
        [4, 1, "A"], [5, 1, "A"], [6, 1, "A"],
    ]
    first = analyze_table(read_survival_table(swapped)).hazard_ratios
    assert first is not None
    assert not math.isfinite(first["logrank_hr"])
    assert not math.isfinite(first["mantel_haenszel_hr"])


def test_two_groups_report_both_hazard_ratios_and_limits():
    result = analyze_table(read_survival_table(TWO_GROUP))
    hr = result.hazard_ratios
    assert hr is not None
    assert math.isfinite(hr["logrank_hr"])
    assert math.isfinite(hr["mantel_haenszel_hr"])
    assert HAZARD_RATIO_LIMITS in result.notes
    three = analyze_table(read_survival_table(THREE_SIG))
    assert three.hazard_ratios is None


def test_median_undefined_when_curve_stays_above_half():
    curve = kaplan_meier([10, 12, 14, 16, 18, 20], [0, 0, 1, 0, 0, 0], "A")
    assert curve.median is None
    assert curve.events == 1
    assert float(curve.survival[-1]) > 0.5


def test_median_averages_a_plateau_at_fifty_percent():
    # Four subjects, two events at day 9: survival falls to 50% and stays
    # there until the next event at day 17. Machin: (9 + 17) / 2 = 13.
    curve = kaplan_meier([9, 9, 17, 20], [1, 1, 1, 0], "P")
    assert curve.survival[0] == pytest.approx(0.5)
    assert curve.median == pytest.approx(13.0)


def test_median_ci_uses_complementary_log_log_not_the_r_log_default():
    curve = kaplan_meier([6, 7, 10, 15, 19, 25], [1, 0, 1, 1, 0, 1], "Drug")
    # Log-log Brookmeyer–Crowley on this curve starts at the first event.
    assert curve.median == pytest.approx(15.0)
    assert curve.median_low == pytest.approx(6.0)
    # The R survfit default log interval is a different quantity; this
    # implementation must not silently switch to it.
    assert curve.median_low != pytest.approx(10.0)


def test_group_with_no_events_is_kept_and_noted():
    rows = [["Time", "Event", "Group"]] + [[10 + i, 0, "A"] for i in range(3)] + [
        [4, 1, "B"], [5, 1, "B"], [6, 1, "B"]
    ]
    result = analyze_table(read_survival_table(rows))
    curve = next(item for item in result.curves if item.group == "A")
    assert curve.events == 0
    assert curve.median is None
    assert any("0 events" in note for note in result.notes)


def test_cox_is_unsupported():
    with pytest.raises(ValueError, match="does not support multivariable Cox"):
        analyze_survival(TWO_GROUP, plot=False, survival_test="cox")
    with pytest.raises(ValueError, match="does not support multivariable Cox"):
        analyze_survival(TWO_GROUP, plot=False, survival_cox=True)
    assert "Cox" in COX_UNSUPPORTED


def test_survival_times_are_not_a_t_test():
    frame = pd.DataFrame(TWO_GROUP[1:], columns=TWO_GROUP[0])
    drug = frame.loc[frame["Group"] == "Drug", "Time"]
    control = frame.loc[frame["Group"] == "Control", "Time"]
    t_p = float(scipy_stats.ttest_ind(drug, control, equal_var=True).pvalue)
    logrank_p = analyze_table(read_survival_table(TWO_GROUP)).p_value
    assert t_p != pytest.approx(logrank_p, rel=1e-3, abs=1e-3)


def test_figure_defaults_step_censor_and_at_risk_without_ci_or_median_line():
    result = analyze_survival(TWO_GROUP, survival_time_unit="days")
    fig = result.figure
    assert fig is not None
    assert len(fig.axes) == 2
    ax = fig.axes[0]
    assert ax.get_ylabel() == "Survival (%)"
    lines = [line for line in ax.lines if line.get_label() in {"Drug", "Control"}]
    assert len(lines) == 2
    # Default: no median reference line (those would be extra dotted lines).
    dotted = [line for line in ax.lines if line.get_linestyle() == ":"]
    assert dotted == []
    assert result.settings.survival_ci_band is False
    assert result.settings.survival_median_line is False
    with_band = analyze_survival(TWO_GROUP, survival_ci_band=True, survival_median_line=True)
    assert any(line.get_linestyle() == ":" for line in with_band.figure.axes[0].lines)


def test_ci_band_stops_where_survival_reaches_zero():
    rows = [
        ["Time", "Event", "Group"],
        [4, 1, "A"], [5, 1, "A"], [6, 1, "A"],
        [7, 1, "B"], [8, 1, "B"], [9, 0, "B"],
    ]
    result = analyze_survival(rows, survival_ci_band=True)
    curve_a = next(curve for curve in result.stats.curves if curve.group == "A")
    assert float(curve_a.survival[-1]) == 0.0
    assert not math.isfinite(float(curve_a.lower[-1]))
    bands = result.figure.axes[0].collections
    assert bands
    extents = []
    for band in bands:
        verts = band.get_paths()[0].vertices
        ys = verts[:, 1]
        # An invented band at S = 0 would run from 0% to 100%.
        assert not (ys.min() <= 0.0 + 1e-9 and ys.max() >= 100.0 - 1e-9)
        extents.append(float(verts[:, 0].max()))
    # The last defined interval of A runs up to the drop at day 6.
    assert any(abs(extent - 6.0) < 1e-9 for extent in extents)


def test_provenance_keys_and_single_figure_verify(tmp_path: Path):
    result = analyze_survival(
        TWO_GROUP, survival_time_unit="days",
        source_workbook="surv.xlsx", source_sheet="Sheet1", source_range="A1:C13",
    )
    info = result.analyses[0].provenance
    assert info["preset"] == "survival"
    assert info["survival_test"] == "logrank"
    assert info["censor_code"] == "1=event,0=censored"
    assert info["time_unit"] == "days"
    assert "layout" not in info
    figure = tmp_path / "survival.png"
    save_figure(result.figure, str(figure))
    recorded = read_figure(str(figure))
    assert recorded.fingerprint == result.fingerprint == fingerprint(TWO_GROUP)
    assert recorded.provenance["survival_test"] == "logrank"

    # Linux CI installs the core package and pytest only; write a CSV rather
    # than an .xlsx that would need openpyxl.
    table_path = tmp_path / "surv.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(TWO_GROUP)
    checked = verify_figure(str(figure), str(table_path))
    assert checked.ok
    assert checked.status == "match"


def test_analyze_preset_survival_matches_analyze_survival():
    a = analyze(TWO_GROUP, "survival", plot=False)
    b = analyze_survival(TWO_GROUP, plot=False)
    assert a.stats.p_value == pytest.approx(b.stats.p_value)
    assert a.fingerprint == b.fingerprint


def test_existing_two_group_numbers_are_untouched(two_group_normal):
    result = analyze(two_group_normal, plot=False)
    assert result.preset == "none"
    assert result.stats.method
    assert ANALYSIS_VERSION == "1.8"


def test_time_unit_stays_off_ordinary_provenance(two_group_normal):
    result = analyze(two_group_normal, plot=False, survival_time_unit="days")
    assert "time_unit" not in result.analyses[0].provenance
    survival = analyze_survival(TWO_GROUP, plot=False, survival_time_unit="days")
    assert survival.analyses[0].provenance["time_unit"] == "days"
