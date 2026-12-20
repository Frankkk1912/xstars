"""Methods paragraph and legend line say what the analysis did."""

import json
from pathlib import Path

import pytest

from xstars import api
from xstars.methods_text import methods_paragraph, significance_legend

CASES = {
    case["name"]: case
    for case in json.loads(
        (Path(api.__file__).parent / "contract" / "analysis_cases.json").read_text("utf-8")
    )["cases"]
}


def paragraph(name, **options):
    case = CASES[name]
    result = api.analyze(case["table"], case["preset"], plot=False,
                         standards=case.get("standards"), **{**case["options"], **options})
    analysis = result.analyses[0]
    reference = "GAPDH" if case["preset"] in ("wb", "qpcr") else ""
    return methods_paragraph(analysis, reference=reference,
                             standard_curve=result.standard_curve, version="9.9.9")


def test_three_groups_vs_control():
    text = paragraph("generic_three_groups")
    assert "mean ± SEM (n = 4 per group)" in text
    assert ("one-way ANOVA, followed by Dunnett's multiple comparisons test comparing each "
            "group with Control") in text
    assert text.endswith(f"XSTARS 9.9.9 (analysis rules {api.ANALYSIS_VERSION}).")


def test_all_pairs_and_sd():
    text = paragraph("generic_three_groups", comparisons="all_pairs", error_bar="sd")
    assert "Tukey's multiple comparisons test comparing all pairs of groups" in text
    assert "mean ± SD" in text


def test_two_groups_nonparametric():
    text = paragraph("generic_two_groups", stats_method="nonparametric")
    assert "two-tailed Mann-Whitney U test" in text


@pytest.mark.parametrize("name, words", [
    ("wb_labeled", "p-AKT band intensities were normalized to GAPDH"),
    ("qpcr_labeled_raw_ct", "2^-ΔΔCt method, with GAPDH as the reference gene"),
    ("cck8_viability", "corrected for the blank (Blank) and expressed as viability (%)"),
    ("elisa_four_pl", "four-parameter logistic (4PL) standard curve"),
])
def test_presets_describe_their_processing(name, words):
    assert words in paragraph(name)


def test_two_way_anova_names_the_factors_and_the_family():
    text = paragraph("grouped_two_way")
    assert "n = 3 per group" in text
    assert ("two-way ANOVA with Time and Group as factors and their interaction "
            "(Type III sums of squares)") in text
    assert ("Tukey's multiple comparisons test comparing all pairs of groups within each Time "
            "on the pooled error of the model, with one family of comparisons per Time") in text
    assert "Time levels were compared through estimated marginal means" in text

    control = paragraph("grouped_two_way", annotation_format="stars", cluster_letters=False,
                        comparisons="vs_control", control_group="Control")
    assert "Dunnett's multiple comparisons test comparing each group with Control" in control
    assert "marginal means" not in control


def test_clusters_on_their_own_and_swapped_factors():
    text = paragraph("grouped_two_way", grouped_stats="per_cluster")
    assert ("Within each Time separately, groups were compared with one-way ANOVA, followed by "
            "Tukey's multiple comparisons test comparing all pairs of groups.") in text
    assert "two-way" not in text
    swapped = paragraph("grouped_two_way", swap_factors=True)
    assert "comparing all pairs of Time levels within each Group" in swapped


def test_two_columns_are_reported_as_one_family():
    table = [["Time", "Control", "Drug"], ["Day 1", 1.02, 1.31], ["Day 1", 0.97, 1.4],
             ["Day 1", 1.1, 1.36], ["Day 3", 1.05, 2.2], ["Day 3", 0.99, 2.05],
             ["Day 3", 1.08, 2.31]]
    result = api.analyze(table, plot=False, grouped_chart=True)
    text = methods_paragraph(result.analyses[0], version="9.9.9")
    assert ("followed by Šídák's multiple comparisons test comparing Drug with Control within "
            "each Time on the pooled error of the model, with the comparisons of all Time "
            "levels as one family") in text


def test_legend_explains_letters():
    letters = api.make_settings(annotation_format="letters")
    assert significance_legend(letters) == (
        "Groups that share a letter are not significantly different (P > 0.05).")
    grouped = api.make_settings(annotation_format="letters", grouped_chart=True,
                                cluster_letters=True)
    assert "lowercase letter" in significance_legend(grouped)
    assert "uppercase letter" in significance_legend(grouped)
    alone = api.make_settings(grouped, grouped_stats="per_cluster")
    assert "uppercase" not in significance_legend(alone)


def test_legend_follows_alpha_and_ns():
    settings = api.make_settings(alpha=0.01, show_ns=False)
    assert significance_legend(settings) == "** P ≤ 0.01; *** P ≤ 0.001; **** P ≤ 0.0001."
    assert significance_legend(api.make_settings()).startswith("* P ≤ 0.05; ** P ≤ 0.01")
