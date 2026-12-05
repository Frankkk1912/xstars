"""Tests for stats_engine.

Reference p-values marked "R" come from R 4.5.2 on the same data:
oneway.test, rstatix::games_howell_test, TukeyHSD, multcomp::glht (Dunnett),
rstatix::dunn_test, car::Anova (Geisser-Greenhouse), t.test + p.adjust and
friedman.test.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from xstars.config import ComparisonMode, PostHoc, PrismConfig, StatsMethod
from xstars.control import find_control_group, is_control_name
from xstars.exact import friedman_exact_p, mann_whitney_exact_p
from xstars.stats_engine import (
    POSTHOC_LABELS,
    StatsEngine,
    _adjust,
    _dunnett_p,
    _max_modulus_p,
    _stars,
    posthoc_choices,
)

UNPAIRED = pd.DataFrame({
    "Control": pd.Series([9.8, 10.4, 10.1, 9.5, 10.9, 10.2]),
    "Low": pd.Series([11.0, 12.1, 10.4, 11.8, 12.6, 11.3]),
    "Mid": pd.Series([11.9, 13.8, 10.7, 14.2, 12.5]),
    "High": pd.Series([13.1, 17.9, 11.6, 15.8, 19.4, 14.0, 16.2]),
})
# Six complete subjects; a seventh row is missing T2 and is left out.
PAIRED = pd.DataFrame({
    "Control": [5.1, 6.3, 4.8, 7.0, 5.9, 6.1, 5.5],
    "T1": [5.9, 7.2, 5.1, 7.9, 6.8, 6.6, 6.0],
    "T2": [6.4, 7.0, 6.2, 8.8, 6.9, 7.7, np.nan],
    "T3": [5.6, 6.9, 5.3, 7.4, 6.0, 6.9, 5.9],
})
ALL_PAIRS = [("Control", "Low"), ("Control", "Mid"), ("Control", "High"),
             ("Low", "Mid"), ("Low", "High"), ("Mid", "High")]


def _run(df, **kwargs):
    return StatsEngine(PrismConfig(**kwargs)).analyze(df)


def _ps(result):
    return [p.p_value for p in result.pairs]


class TestStars:
    def test_thresholds(self):
        assert [_stars(p) for p in (0.0001, 0.001, 0.01, 0.05, 0.1)] == [
            "****", "***", "**", "*", "ns",
        ]

    def test_not_computed(self):
        assert _stars(float("nan")) == "n/a"


class TestAutoUnpaired:
    """Auto runs the equal-variance tests, as GraphPad Prism does by default."""

    def test_two_groups_use_the_unpaired_t_test(self, two_group_normal):
        result = _run(two_group_normal)
        a, b = two_group_normal["Control"], two_group_normal["Treatment"]
        expected = stats.ttest_ind(a, b).pvalue
        assert result.pairs[0].test_name == "Unpaired t-test"
        assert result.pairs[0].p_value == pytest.approx(expected, abs=1e-12)
        assert result.selection == "Auto"
        assert result.decision_path == "Auto: 2 groups → Unpaired t-test"

    def test_skewed_data_still_use_the_t_test(self, two_group_nonnormal):
        """Auto does not switch to Mann-Whitney when normality fails."""
        result = _run(two_group_nonnormal)
        assert result.pairs[0].test_name == "Unpaired t-test"
        assert np.isfinite(result.normality_pvalues["Control"])

    def test_all_pairs_is_anova_and_tukey(self):
        result = _run(UNPAIRED, comparisons=ComparisonMode.ALL_PAIRS)
        chosen = _run(UNPAIRED, comparisons=ComparisonMode.ALL_PAIRS,
                      stats_method=StatsMethod.EQUAL_VARIANCE)
        assert result.method == "One-way ANOVA + Tukey"
        assert result.selection == "Auto"
        assert _ps(result) == _ps(chosen)
        assert result.omnibus_p == chosen.omnibus_p

    def test_recognised_control_gives_dunnett(self):
        result = _run(UNPAIRED)
        assert result.control_group == "Control"
        assert result.method == "One-way ANOVA + Dunnett"
        assert result.decision_path == "Auto: 4 groups → One-way ANOVA → Dunnett vs Control"
        assert ["Chosen by", "Auto"] in result.summary

    def test_figures_made_by_1_5_0_keep_welch(self, two_group_normal):
        """1.5.0's Auto ran Welch tests; its figures are rebuilt the same way."""
        result = _run(UNPAIRED, analysis_version="1.5.0")
        assert result.selection == "Auto"
        assert result.method == "Welch's ANOVA + Dunnett T3"
        assert _ps(result) == _ps(_run(UNPAIRED, stats_method=StatsMethod.WELCH))
        two = _run(two_group_normal, analysis_version="1.5.0")
        assert two.pairs[0].test_name == "Welch's t-test"

    def test_figures_made_by_1_5_0_keep_scipys_rank_tests(self):
        """1.5.0 used SciPy's defaults: no exact Kruskal-Wallis or Friedman P,
        Mann-Whitney and Wilcoxon as SciPy chose. New analyses give the exact P."""
        a, b, c = [1.1, 2.4, 3.0, 4.2], [2.9, 3.8, 5.1, 6.6], [5.5, 6.1, 7.3, 8.0]
        three = pd.DataFrame({"A": a, "B": b, "C": c})
        two = pd.DataFrame({"A": a, "B": b})
        nonpar = {"stats_method": StatsMethod.NONPARAMETRIC}
        old = _run(three, analysis_version="1.5.0", **nonpar)
        assert old.omnibus_p == pytest.approx(stats.kruskal(a, b, c).pvalue, rel=1e-12)
        assert old.p_exact is None
        assert _run(three, **nonpar).p_exact is True
        for paired, test in ((True, stats.wilcoxon), (False, stats.mannwhitneyu)):
            old = _run(two, analysis_version="1.5.0", paired=paired, **nonpar)
            expected = test(a, b) if paired else test(a, b, alternative="two-sided")
            assert old.pairs[0].p_value == pytest.approx(expected.pvalue, rel=1e-12)
            assert old.p_exact is None
        friedman = _run(three, analysis_version="1.5.0", paired=True, **nonpar)
        assert friedman.omnibus_p == pytest.approx(
            stats.friedmanchisquare(a, b, c).pvalue, rel=1e-12)


class TestWelch:
    def test_welch_anova_matches_r(self):
        result = _run(UNPAIRED, stats_method=StatsMethod.WELCH,
                      comparisons=ComparisonMode.ALL_PAIRS)
        assert result.omnibus_test == "Welch's ANOVA"
        assert result.omnibus_statistic == pytest.approx(12.9509566740583, rel=1e-10)
        assert result.omnibus_df[1] == pytest.approx(9.73837848965187, rel=1e-10)
        assert result.omnibus_p == pytest.approx(0.000974796586527856, rel=1e-8)

    def test_games_howell_matches_r(self):
        result = _run(UNPAIRED, stats_method=StatsMethod.WELCH,
                      comparisons=ComparisonMode.ALL_PAIRS)
        assert result.method == "Welch's ANOVA + Games-Howell"
        assert result.pair_tuples == ALL_PAIRS
        r = [0.0258487838150826, 0.0526152593854896, 0.00796196009588512,
             0.481530447735619, 0.0334246076323089, 0.162532240576822]
        assert _ps(result) == pytest.approx(r, abs=1e-7)

    def test_two_groups_welch_t(self, two_group_normal):
        result = _run(two_group_normal, stats_method=StatsMethod.WELCH)
        a, b = two_group_normal["Control"], two_group_normal["Treatment"]
        assert result.pairs[0].test_name == "Welch's t-test"
        assert result.pairs[0].p_value == pytest.approx(
            stats.ttest_ind(a, b, equal_var=False).pvalue, abs=1e-12)

    def test_recognised_control_gives_dunnett_t3(self):
        result = _run(UNPAIRED, stats_method=StatsMethod.WELCH)
        assert result.control_group == "Control"
        assert result.method == "Welch's ANOVA + Dunnett T3"
        assert result.pair_tuples == [("Control", "Low"), ("Control", "Mid"),
                                      ("Control", "High")]
        assert result.decision_path == (
            "User: 4 groups → Welch's ANOVA → Dunnett T3 vs Control"
        )
        # Regression values from XSTARS (exact studentized maximum modulus with
        # the Welch df rounded to a whole number). The distribution is checked
        # against R's mvtnorm and GraphPad Prism in validation/stats, and
        # reduces to the t-test for one comparison below.
        assert _ps(result) == pytest.approx(
            [0.0184304, 0.0364299, 0.0065928], abs=1e-7
        )

    def test_vs_control_corrects_for_fewer_comparisons(self):
        vs_control = _ps(_run(UNPAIRED, stats_method=StatsMethod.WELCH,
                              posthoc=PostHoc.DUNNETT_T3))
        all_pairs = _run(
            UNPAIRED, stats_method=StatsMethod.WELCH,
            comparisons=ComparisonMode.ALL_PAIRS, posthoc=PostHoc.DUNNETT_T3,
        )
        for pair, p in zip(all_pairs.pairs[:3], vs_control, strict=True):
            assert p < pair.p_value


class TestUserChoice:
    def test_equal_variance_all_pairs_is_tukey(self):
        result = _run(UNPAIRED, stats_method=StatsMethod.EQUAL_VARIANCE,
                      comparisons=ComparisonMode.ALL_PAIRS)
        assert result.method == "One-way ANOVA + Tukey"
        r = [0.503718454204592, 0.106839436806491, 9.40239590737635e-05,
             0.716134775934574, 0.00262266044324921, 0.0462480301867956]
        assert _ps(result) == pytest.approx(r, abs=1e-8)

    def test_equal_variance_vs_control_is_exact_dunnett(self):
        result = _run(UNPAIRED, stats_method=StatsMethod.EQUAL_VARIANCE)
        assert result.method == "One-way ANOVA + Dunnett"
        # R's multcomp integrates by randomised quadrature (about 1e-4).
        r = [0.373824680448817, 0.0648246496264758, 3.51798470299425e-05]
        assert _ps(result) == pytest.approx(r, abs=2e-4)

    def test_nonparametric_is_dunn(self):
        raw = {("Control", "Low"): 0.0791141273267082, ("Control", "Mid"): 0.0125733070229792,
               ("Control", "High"): 6.88467721066126e-05, ("Low", "Mid"): 0.411364375867015,
               ("Low", "High"): 0.0309196412570374, ("Mid", "High"): 0.229760828060261}
        all_pairs = _run(UNPAIRED, stats_method=StatsMethod.NONPARAMETRIC,
                         comparisons=ComparisonMode.ALL_PAIRS)
        assert all_pairs.method == "Kruskal-Wallis + Dunn"
        assert _ps(all_pairs) == pytest.approx(
            [min(1, raw[pair] * 6) for pair in ALL_PAIRS], abs=1e-10
        )
        vs_control = _run(UNPAIRED, stats_method=StatsMethod.NONPARAMETRIC)
        assert _ps(vs_control) == pytest.approx(
            [min(1, raw[pair] * 3) for pair in ALL_PAIRS[:3]], abs=1e-10
        )

    def test_equal_variance_two_groups(self, two_group_normal):
        result = _run(two_group_normal, stats_method=StatsMethod.EQUAL_VARIANCE)
        a, b = two_group_normal["Control"], two_group_normal["Treatment"]
        assert result.pairs[0].test_name == "Unpaired t-test"
        assert result.pairs[0].p_value == pytest.approx(stats.ttest_ind(a, b).pvalue)

    def test_mann_whitney(self, two_group_nonnormal):
        result = _run(two_group_nonnormal, stats_method=StatsMethod.NONPARAMETRIC)
        a, b = two_group_nonnormal["Control"], two_group_nonnormal["Treatment"]
        assert result.pairs[0].test_name == "Mann-Whitney U"
        assert result.pairs[0].statistic == stats.mannwhitneyu(a, b).statistic
        # Exact, as in Prism, ties or not (validated against brute force in
        # test_exact.py and against R's exactRankTests in validation/stats)
        assert result.p_exact is True
        assert result.pairs[0].p_value == pytest.approx(mann_whitney_exact_p(a, b), abs=1e-15)
        assert ["P value", "Exact"] in result.summary

    def test_choice_is_recorded_with_what_auto_would_run(self):
        result = _run(UNPAIRED, stats_method=StatsMethod.WELCH)
        assert result.selection == "User"
        assert result.auto_method == "One-way ANOVA + Dunnett"
        assert ["Chosen by", "User (Auto: One-way ANOVA + Dunnett)"] in result.summary
        assert result.decision_path.startswith("User: ")

    def test_choosing_only_the_posthoc_counts_as_user(self):
        result = _run(UNPAIRED, comparisons=ComparisonMode.ALL_PAIRS,
                      posthoc=PostHoc.HOLM_SIDAK)
        assert result.selection == "User"
        assert result.method == "One-way ANOVA + Holm-Šídák"

    def test_posthoc_that_does_not_fit_is_refused(self):
        with pytest.raises(ValueError, match="Dunnett T3 does not fit"):
            _run(UNPAIRED, posthoc=PostHoc.DUNNETT_T3)  # Auto is not Welch

    @pytest.mark.parametrize("posthoc", [PostHoc.HOLM_SIDAK, PostHoc.BONFERRONI])
    def test_pooled_t_corrections(self, posthoc):
        result = _run(UNPAIRED, stats_method=StatsMethod.EQUAL_VARIANCE, posthoc=posthoc)
        assert result.method == f"One-way ANOVA + {POSTHOC_LABELS[posthoc]}"
        assert all(0 <= p <= 1 for p in _ps(result))

    def test_choices_per_setting(self):
        assert posthoc_choices(StatsMethod.AUTO, False, False) == [
            PostHoc.TUKEY, PostHoc.HOLM_SIDAK, PostHoc.BONFERRONI]
        assert posthoc_choices(StatsMethod.AUTO, False, True)[0] is PostHoc.DUNNETT
        assert posthoc_choices(StatsMethod.WELCH, False, False) == [
            PostHoc.GAMES_HOWELL, PostHoc.DUNNETT_T3]
        assert posthoc_choices(StatsMethod.WELCH, False, True) == [PostHoc.DUNNETT_T3]
        assert posthoc_choices(StatsMethod.EQUAL_VARIANCE, False, True)[0] is PostHoc.DUNNETT
        assert posthoc_choices(StatsMethod.EQUAL_VARIANCE, False, False)[0] is PostHoc.TUKEY
        assert posthoc_choices(StatsMethod.NONPARAMETRIC, True, True) == [PostHoc.DUNN]
        assert posthoc_choices(StatsMethod.AUTO, True, False) == [
            PostHoc.HOLM, PostHoc.BONFERRONI]


class TestComparisons:
    def test_control_group_name_still_works(self, three_group_normal):
        result = _run(three_group_normal, control_group="B")
        assert result.pair_tuples == [("B", "A"), ("B", "C")]

    def test_unrecognised_names_compare_all_pairs(self, three_group_normal):
        result = _run(three_group_normal)
        assert result.control_group is None
        assert len(result.pairs) == 3
        assert ["Comparisons", "All pairwise"] in result.summary

    def test_all_pairs_overrides_a_recognised_control(self):
        result = _run(UNPAIRED, comparisons=ComparisonMode.ALL_PAIRS)
        assert result.control_group is None and len(result.pairs) == 6

    def test_preset_control_is_used(self):
        result = _run(UNPAIRED, preset_control_group="Mid")
        assert result.control_group == "Mid"

    def test_vs_control_needs_a_known_group(self):
        with pytest.raises(ValueError, match="not one of the groups"):
            _run(UNPAIRED, comparisons=ComparisonMode.VS_CONTROL, control_group="Nope")


class TestPaired:
    def test_two_groups_paired_t(self, paired_data):
        result = _run(paired_data, paired=True)
        a, b = paired_data.iloc[:, 0], paired_data.iloc[:, 1]
        assert result.pairs[0].test_name == "Paired t-test"
        assert result.pairs[0].p_value == pytest.approx(stats.ttest_rel(a, b).pvalue)

    def test_two_groups_wilcoxon_when_chosen(self, paired_data):
        result = _run(paired_data, paired=True, stats_method=StatsMethod.NONPARAMETRIC)
        assert result.pairs[0].test_name == "Wilcoxon signed-rank"

    def test_repeated_measures_matches_r(self):
        result = _run(PAIRED, paired=True)
        assert result.omnibus_test == "Repeated-measures ANOVA (Geisser-Greenhouse)"
        assert result.omnibus_statistic == pytest.approx(22.6873198847262, rel=1e-10)
        assert result.sphericity_epsilon == pytest.approx(0.623913156122079, rel=1e-10)
        assert result.omnibus_p == pytest.approx(0.000290415433056728, rel=1e-8)
        assert result.paired_rows == 6 and result.excluded_rows == 1
        assert ["Paired rows", "6 used, 1 with a missing value left out"] in result.summary

    def test_paired_holm_vs_control_matches_r(self):
        result = _run(PAIRED, paired=True)
        assert result.method == "Repeated-measures ANOVA (Geisser-Greenhouse) + Holm"
        r = [0.00202470179090843, 0.00151312399019865, 0.00373666803215271]
        assert _ps(result) == pytest.approx(r, abs=1e-12)

    def test_friedman_statistic_matches_r_and_p_is_exact(self):
        result = _run(PAIRED, paired=True, stats_method=StatsMethod.NONPARAMETRIC)
        assert result.method == "Friedman + Dunn"
        # R's friedman.test gives the same statistic and P = 0.00181664896657232
        # from the chi-square distribution; (4!)^6 arrangements are few enough
        # for the exact P, as Prism computes it.
        assert result.omnibus_statistic == pytest.approx(15.0, rel=1e-12)
        assert result.p_exact is True
        complete = PAIRED.dropna().to_numpy()
        assert result.omnibus_p == pytest.approx(friedman_exact_p(complete), abs=1e-15)
        assert ["P value", "Exact"] in result.summary

    def test_needs_two_complete_rows(self):
        df = pd.DataFrame({"A": [1.0, 2.0, np.nan], "B": [1.0, np.nan, 3.0],
                           "C": [np.nan, 2.0, 3.0]})
        with pytest.raises(ValueError, match="at least 2 rows"):
            _run(df, paired=True)


class TestEdgeCases:
    def test_single_group_raises(self):
        with pytest.raises(ValueError, match="at least 2 groups"):
            StatsEngine().analyze(pd.DataFrame({"Only": [1, 2, 3, 4, 5]}))

    def test_identical_constant_groups_give_no_p_value(self):
        df = pd.DataFrame({"A": [5.0] * 5, "B": [5.0] * 5})
        result = StatsEngine().analyze(df)
        assert not np.isfinite(result.pairs[0].p_value)
        assert result.pairs[0].stars == "n/a"
        assert not result.all_normal

    def test_constant_group_skips_welch_anova_but_compares(self):
        df = UNPAIRED.copy()
        df["Control"] = pd.Series([1.0] * 6)
        result = _run(df, stats_method=StatsMethod.WELCH)
        assert result.omnibus_p is None or not np.isfinite(result.omnibus_p)
        assert all(np.isfinite(_ps(result)))
        notes = [row[1] for row in result.summary if row[0] == "Note"]
        assert notes and "Welch's ANOVA" in notes[0]

    def test_parametric_needs_two_values_per_group(self):
        df = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, np.nan, np.nan]})
        with pytest.raises(ValueError, match="at least 2 values"):
            StatsEngine().analyze(df)


class TestDistributions:
    @pytest.mark.parametrize("df", [2, 4.5, 11, 60])
    @pytest.mark.parametrize("t", [0.3, 2.0, 6.0, 25.0])
    def test_one_comparison_reduces_to_t(self, t, df):
        expected = 2 * stats.t.sf(t, df)
        assert _max_modulus_p(t, 1, df) == pytest.approx(expected, rel=1e-8)
        assert _dunnett_p(t, [np.sqrt(0.5)], df) == pytest.approx(expected, rel=1e-6)

    def test_holm_and_bonferroni_match_r_p_adjust(self):
        raw = [0.01, 0.04, 0.03, 0.2]
        # p.adjust(c(.01,.04,.03,.2), "holm") / "bonferroni"
        assert _adjust(raw, PostHoc.HOLM) == pytest.approx([0.04, 0.09, 0.09, 0.2])
        assert _adjust(raw, PostHoc.BONFERRONI) == pytest.approx([0.04, 0.16, 0.12, 0.8])

    def test_holm_sidak(self):
        raw = [0.01, 0.04, 0.03]
        expected = [1 - 0.99**3, 1 - 0.96**1, 1 - 0.97**2]
        expected[1] = max(expected[1], expected[2])
        assert _adjust(raw, PostHoc.HOLM_SIDAK) == pytest.approx(expected)

    def test_missing_p_stays_missing(self):
        adjusted = _adjust([0.01, float("nan"), 0.02], PostHoc.HOLM)
        assert np.isnan(adjusted[1]) and adjusted[0] == pytest.approx(0.03)


class TestControlNames:
    @pytest.mark.parametrize("name", [
        "Control", "ctrl", "CON", "Vehicle", "NC", "siNC", "si-NC", "shCtrl",
        "miR-NC", "Mock", "DMSO", "PBS", "Sham", "对照组", "Control group", "Ad-GFP",
    ])
    def test_recognised(self, name):
        assert is_control_name(name)

    @pytest.mark.parametrize("name", ["siRNA", "Treatment", "WT", "KO", "Blank", "Low", "OE"])
    def test_not_recognised(self, name):
        assert not is_control_name(name)

    def test_two_controls_are_ambiguous(self):
        assert find_control_group(["Control", "DMSO", "Drug"]) is None
        assert find_control_group(["siNC", "siA", "siB"]) == "siNC"
        assert find_control_group(["A", "B"]) is None
