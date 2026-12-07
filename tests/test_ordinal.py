"""Scores (ordinal data): recognised, and run with the rank tests under Auto."""

import numpy as np
import pandas as pd
import pytest

from xstars import artifacts
from xstars.config import (
    DataType,
    PostHoc,
    PrismConfig,
    StatsMethod,
    detects_ordinal,
    posthoc_choices,
)
from xstars.data_type import frame_looks_ordinal, ordinal_levels
from xstars.stats_engine import StatsEngine

# Longa neurological scores (0-4) after MCAO, n = 8 per group
SCORES = pd.DataFrame({
    "Sham": [0, 0, 0, 1, 0, 0, 0, 1],
    "MCAO": [3, 3, 2, 3, 4, 3, 2, 3],
    "Drug L": [2, 3, 2, 2, 3, 1, 2, 3],
    "Drug H": [1, 2, 1, 2, 1, 2, 1, 1],
})
# TUNEL-positive cells per field: whole numbers, but nearly all different
COUNTS = pd.DataFrame({
    "Sham": [42, 38, 45, 40, 36, 44, 41, 39],
    "MCAO": [158, 172, 149, 165, 181, 154, 169, 160],
    "Drug L": [140, 151, 133, 162, 145, 138, 156, 149],
    "Drug H": [96, 108, 88, 115, 102, 93, 110, 99],
})


def run(data, **settings):
    settings.setdefault("control_group", "MCAO" if "MCAO" in data else None)
    return StatsEngine(PrismConfig(**settings)).analyze(data)


def rows(result):
    return dict((label, value) for label, value in result.summary)


# ── Recognising scores ─────────────────────────────────────────────────

def test_scores_are_recognised():
    levels = ordinal_levels(SCORES[c].to_numpy() for c in SCORES)
    assert levels is not None
    assert levels.values == (0, 1, 2, 3, 4)
    assert levels.describe() == "5 distinct whole numbers, 0–4"
    assert frame_looks_ordinal(SCORES)


def test_half_point_scales_are_scores():
    halves = [np.array([0, 0.5, 1, 1, 0.5, 0]), np.array([2, 1.5, 2, 2.5, 2, 1.5])]
    levels = ordinal_levels(halves)
    assert levels is not None
    assert levels.describe() == "6 distinct values, 0–2.5"


@pytest.mark.parametrize("arrays", [
    [COUNTS[c].to_numpy() for c in COUNTS],  # many different counts
    [np.array([12, 15, 18]), np.array([25, 22, 28]), np.array([9, 11, 14])],  # few counts
    [np.array([1.2, 1.4, 0.9, 1.2]), np.array([2.1, 1.9, 2.1, 2.4])],  # measurements
    [np.arange(12.0), np.arange(12.0)],  # 12 levels: too many for a score
    [np.array([1, 2]), np.array([1])],  # too few values to tell
    [np.array([3, 3, 3]), np.array([3, 3, 3])],  # one value only
])
def test_other_data_are_continuous(arrays):
    assert ordinal_levels(arrays) is None


def test_missing_values_are_ignored():
    with_gaps = SCORES.astype(float)
    with_gaps.iloc[0, 0] = np.nan
    assert frame_looks_ordinal(with_gaps)


# ── What Auto runs ─────────────────────────────────────────────────────

def test_auto_runs_rank_tests_on_scores():
    result = run(SCORES)
    assert result.method == "Kruskal-Wallis + Dunn"
    assert result.ordinal is True
    assert result.auto_method == "Kruskal-Wallis + Dunn"
    assert rows(result)["Chosen by"] == "Auto (ordinal data detected)"
    assert rows(result)["Data type"] == "Ordinal (detected: 5 distinct whole numbers, 0–4)"
    assert "Note" not in rows(result)
    assert "ordinal" in result.decision_path
    # The same tests as choosing them
    chosen = run(SCORES, stats_method=StatsMethod.NONPARAMETRIC)
    assert [p.p_value for p in result.pairs] == [p.p_value for p in chosen.pairs]
    assert rows(chosen)["Chosen by"] == "User (Auto: Kruskal-Wallis + Dunn)"


def test_auto_runs_anova_on_measurements():
    result = run(COUNTS)
    assert result.method == "One-way ANOVA + Dunnett"
    assert result.ordinal is False
    assert rows(result)["Chosen by"] == "Auto"
    assert rows(result)["Data type"] == "Continuous (detected)"


@pytest.mark.parametrize("paired, groups, expected", [
    (False, ["MCAO", "Sham"], "Mann-Whitney U"),
    (True, ["MCAO", "Sham"], "Wilcoxon signed-rank"),
    (True, ["Sham", "MCAO", "Drug L", "Drug H"], "Friedman + Dunn"),
])
def test_auto_picks_the_rank_test_for_the_design(paired, groups, expected):
    result = run(SCORES[groups], paired=paired)
    assert result.method == expected


def test_continuous_overrides_detection():
    result = run(SCORES, data_type=DataType.CONTINUOUS)
    assert result.method == "One-way ANOVA + Dunnett"
    assert rows(result)["Chosen by"] == "Auto"
    assert rows(result)["Data type"] == "Continuous (set by user)"


def test_ordinal_overrides_detection():
    result = run(COUNTS, data_type=DataType.ORDINAL)
    assert result.method == "Kruskal-Wallis + Dunn"
    assert rows(result)["Chosen by"] == "Auto (Data type set to Ordinal)"
    assert rows(result)["Data type"] == "Ordinal (set by user)"


def test_a_parametric_test_on_scores_is_noted():
    result = run(SCORES, stats_method=StatsMethod.EQUAL_VARIANCE)
    assert result.method == "One-way ANOVA + Dunnett"
    assert result.ordinal is False
    assert rows(result)["Chosen by"] == "User (Auto: Kruskal-Wallis + Dunn)"
    assert rows(result)["Note"] == (
        "These values look like scores; Kruskal-Wallis + Dunn usually fits them better."
    )


def test_a_picked_parametric_posthoc_gives_way_to_dunn_under_auto():
    result = run(SCORES, posthoc=PostHoc.HOLM_SIDAK)
    assert result.method == "Kruskal-Wallis + Dunn"


def test_scores_alone_may_have_one_value_per_group():
    data = pd.DataFrame({"A": [0, 1, 1, 1, 0, 1], "B": [3] + [np.nan] * 5})
    assert run(data).method == "Mann-Whitney U"


@pytest.mark.parametrize("version", ["1.5.0", "1.5.1"])
def test_figures_made_before_1_6_keep_their_tests(version):
    assert not detects_ordinal(version)
    result = run(SCORES, analysis_version=version)
    assert result.method.startswith(("One-way ANOVA", "Welch's ANOVA"))
    assert result.data_type == ""
    assert "Data type" not in rows(result)


def test_posthoc_choices_follow_scores():
    assert posthoc_choices(StatsMethod.AUTO, False, True, ordinal=True) == [PostHoc.DUNN]
    assert posthoc_choices(StatsMethod.AUTO, False, True)[0] is PostHoc.DUNNETT


# ── Saved with the figure ──────────────────────────────────────────────

def test_data_type_and_reason_survive_a_rebuild():
    config = PrismConfig(data_type=DataType.ORDINAL)
    restored = artifacts._config_from_dict(artifacts._config_to_dict(config))
    assert restored.data_type is DataType.ORDINAL
    result = run(SCORES)
    again = artifacts._stats_from_dict(artifacts._stats_to_dict(result))
    assert again.ordinal is True
    assert again.data_type == result.data_type
    assert again.auto_reason == "ordinal data detected"


def test_figures_saved_before_1_6_restore_without_a_data_type():
    snapshot = artifacts._config_to_dict(PrismConfig())
    del snapshot["data_type"]
    assert artifacts._config_from_dict(snapshot).data_type is DataType.AUTO
    stats = artifacts._stats_to_dict(run(COUNTS))
    for key in ("ordinal", "data_type", "auto_reason"):
        del stats[key]
    restored = artifacts._stats_from_dict(stats)
    assert restored.ordinal is False and restored.data_type == ""


def test_data_type_is_not_a_saved_default(tmp_path):
    path = tmp_path / "settings.json"
    PrismConfig(data_type=DataType.ORDINAL).save(path)
    assert PrismConfig.load(path).data_type is DataType.AUTO
