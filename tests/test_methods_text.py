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
    assert text.endswith("XSTARS 9.9.9 (analysis rules 1.6).")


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


def test_legend_follows_alpha_and_ns():
    settings = api.make_settings(alpha=0.01, show_ns=False)
    assert significance_legend(settings) == "** P ≤ 0.01; *** P ≤ 0.001; **** P ≤ 0.0001."
    assert significance_legend(api.make_settings()).startswith("* P ≤ 0.05; ** P ≤ 0.01")
