"""The MCP server gives an agent the same numbers as the public API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

pytest.importorskip("mcp", reason="the MCP server needs the optional mcp package")

from mcp import Client  # noqa: E402

from xstars import api  # noqa: E402
from xstars import mcp_server  # noqa: E402

CASES = {
    case["name"]: case
    for case in json.loads(
        (Path(api.__file__).parent / "contract" / "analysis_cases.json").read_text("utf-8")
    )["cases"]
}


def call(name: str, arguments: dict | None = None):
    async def run():
        async with Client(mcp_server.server) as client:
            return await client.call_tool(name, arguments or {})

    return asyncio.run(run())


def ok(name: str, arguments: dict | None = None) -> dict:
    result = call(name, arguments)
    assert not result.is_error, result.content[0].text
    return result.structured_content


def test_lists_the_tools():
    async def run():
        async with Client(mcp_server.server) as client:
            return await client.list_tools()

    names = {tool.name for tool in asyncio.run(run()).tools}
    assert names == {"list_presets", "analyze", "redraw", "data_check", "read_figure",
                     "verify_figure", "find_source"}


def test_list_presets_names_every_setting():
    data = ok("list_presets")
    assert set(data["presets"]) == set(api.PRESETS)
    assert data["xstars_version"] == api.version()
    look = data["settings"]["look"]
    assert "journal_palette" in look and "nature" in look["journal_palette"]
    for group in data["settings"].values():
        for name in group:
            api.make_settings(**{name: _example_value(name, group[name])})


def _example_value(name, help_value):
    if isinstance(help_value, list):
        return help_value[0]
    defaults = api.make_settings()
    return getattr(defaults, name)


@pytest.mark.parametrize("name", sorted(CASES))
def test_analyze_matches_the_contract_cases(name):
    case = CASES[name]
    arguments = {"preset": case["preset"], "table": case["table"],
                 "settings": case["options"], "figure": False}
    if "standards" in case:
        arguments["standards"] = case["standards"]
    data = ok("analyze", arguments)
    assert data["fingerprint"] == case["fingerprint"]
    assert data["labeled"] == case["labeled"]
    tolerance = case.get("tolerance", {}).get("relative", 1e-9)
    assert len(data["analyses"]) == len(case["analyses"])
    for got, expected in zip(data["analyses"], case["analyses"]):
        assert got["name"] == expected["name"]
        assert got["test"] == expected["method"]
        assert got["chosen_by"] == expected["selection"]
        for pair, want in zip(got["comparisons"], expected["pairs"], strict=True):
            assert (pair["group_a"], pair["group_b"]) == (want["a"], want["b"])
            assert pair["p_value"] == pytest.approx(want["p"], rel=tolerance)
            assert pair["significance"] == want["stars"]
        assert got["methods_text"].startswith(("Data are", "Band", "p-AKT", "IL6", "Absorbance",
                                               "Concentrations", "Technical", "Counts"))
        if "letters" in expected:
            assert got["letters"] == expected["letters"]
        if "grouped" in expected:
            _check_grouped(got["grouped"], expected["grouped"], tolerance)
        assert f"XSTARS {api.version()}" in got["methods_text"]


def _check_grouped(got, expected, tolerance):
    assert got["analysis"] == expected["mode"]
    assert (got["cluster_factor"], got["series_factor"]) == (
        expected["cluster_factor"], expected["series_factor"])
    rows = [*expected["effects"], expected["residual"]]
    for row, want in zip(got["anova"], rows, strict=True):
        assert row["source"] == want["source"]
        assert row["ss"] == pytest.approx(want["ss"], rel=tolerance)
        assert row["df"] == want["df"]
        if want["p"] is not None:
            assert row["p_value"] == pytest.approx(want["p"], rel=tolerance)
    for cluster, want in zip(got["within_clusters"], expected["within"], strict=True):
        assert cluster["cluster"] == want["name"]
        assert cluster["letters"] == want["letters"]
        for pair, wanted in zip(cluster["comparisons"], want["pairs"], strict=True):
            assert (pair["group_a"], pair["group_b"]) == (wanted["a"], wanted["b"])
            assert pair["p_value"] == pytest.approx(wanted["p"], rel=tolerance)
    between = got["between_clusters"]
    assert between["letters"] == expected["between_letters"]
    for pair, wanted in zip(between["comparisons"], expected["between"], strict=True):
        assert pair["p_value"] == pytest.approx(wanted["p"], rel=tolerance)


def test_grouped_chart_gives_cells_a_two_way_table_and_a_redraw(tmp_path):
    case = CASES["grouped_two_way"]
    data = ok("analyze", {"table": case["table"], "settings": case["options"],
                          "figure_path": str(tmp_path / "grouped.png")})
    analysis = data["analyses"][0]
    assert analysis["test"].startswith("Two-way ANOVA")
    assert analysis["comparisons"] == []
    cells = analysis["groups"]
    assert len(cells) == 9 and {"cluster", "name", "n", "mean"} <= set(cells[0])
    assert all(cell["n"] == 3 for cell in cells)
    assert "two-way ANOVA with Time and Group as factors" in analysis["methods_text"]
    assert "lowercase letter" in analysis["figure_legend"]
    assert data["settings_used"]["grouped_chart"] is True
    assert (tmp_path / "grouped.png").exists()

    again = ok("redraw", {"analysis_id": data["analysis_id"],
                          "look": {"annotation_format": "stars", "cluster_letters": False}})
    assert again["figure_legend"].startswith("* P ≤ 0.05")
    # Back to letters: the analysis stored them, so no new analysis is needed.
    ok("redraw", {"analysis_id": data["analysis_id"], "look": {"annotation_format": "letters"}})
    result = call("redraw", {"analysis_id": data["analysis_id"], "look": {"swap_factors": True}})
    assert result.is_error and "would change the statistics" in result.content[0].text


def test_grouped_wb_reports_the_rows_left_out():
    """Also when the proteins keep different numbers of rows."""
    rows = [["Label", "Control", "A", "B"]]
    for name, scale in (("AKT", 1.0), ("ERK", 1.4), ("GAPDH", 3.0)):
        for k in range(4):
            rows.append([name, *(scale * v * (1 + 0.07 * k * (j + 1)) for j, v in enumerate((100, 170, 60)))])
    rows[2][2] = None
    result = ok("analyze", {"table": rows, "preset": "wb", "settings": {
        "grouped_chart": True, "preset_wb_matched": True}})
    analysis = result["analyses"][0]
    assert "paired_rows" not in analysis and analysis["excluded_rows"] == 1


def test_redraw_cannot_invent_letters():
    case = CASES["generic_three_groups"]
    data = ok("analyze", {"table": case["table"], "figure": False})
    result = call("redraw", {"analysis_id": data["analysis_id"],
                             "look": {"annotation_format": "letters"}})
    assert result.is_error and "Run analyze" in result.content[0].text
    lettered = ok("analyze", {"table": CASES["generic_letters"]["table"], "figure": False,
                              "settings": CASES["generic_letters"]["options"]})
    assert set(lettered["analyses"][0]["letters"].values()) <= {"a", "b", "c", "ab", "bc", "abc"}
    ok("redraw", {"analysis_id": lettered["analysis_id"], "look": {"figure_size": "slides"}})


def test_analyze_text_table_and_methods_paragraph():
    text = "Control\tLow\tHigh\n10.1\t12.4\t15.8\n9.6\t13.0\t16.4\n10.4\t12.1\t17.1\n9.9\t12.8\t15.2\n"
    data = ok("analyze", {"table": text, "figure": False})
    analysis = data["analyses"][0]
    assert analysis["test"] == "One-way ANOVA + Dunnett"
    assert "Dunnett's multiple comparisons test comparing each group with Control" in (
        analysis["methods_text"])
    assert "n = 4 per group" in analysis["methods_text"]
    assert [group["n"] for group in analysis["groups"]] == [4, 4, 4]
    assert data["fingerprint"] == CASES["generic_three_groups"]["fingerprint"]


DOSES = [
    ["Blank", "Control", "0.1 uM", "0.3 uM", "1 uM", "3 uM", "10 uM", "30 uM"],
    [0.081, 1.452, 1.391, 1.302, 1.051, 0.702, 0.348, 0.171],
    [0.079, 1.498, 1.402, 1.276, 1.021, 0.688, 0.331, 0.182],
    [0.083, 1.420, 1.368, 1.334, 1.077, 0.655, 0.362, 0.165],
]


@pytest.mark.parametrize("figure", [True, False])
@pytest.mark.parametrize("dose_figure", ["groups", "dose_response", "both"])
def test_cck8_returns_the_ic50_the_sheet_shows(figure, dose_figure):
    from xstars.application import analysis as engine

    settings = {"preset_fit_ic50": True, "preset_dose_figure": dose_figure}
    data = ok("analyze", {"preset": "cck8", "table": DOSES, "figure": figure, "settings": settings})
    fit = data["dose_response"]
    assert 2 < fit["ic50"] < 4
    low, high = fit["ic50_95ci"]
    assert low < fit["ic50"] < high
    assert fit["unit"] == "µM" and fit["method"] == "three_pl" and fit["r_squared"] > 0.98
    assert "IC50 (concentration giving 50% viability) was estimated from a three-parameter" in (
        data["analyses"][0]["methods_text"])

    config = api.make_settings(settings, experiment_preset="cck8", preset_control_group="Control",
                               preset_blank_group="Blank")
    frame = pd.DataFrame(DOSES[1:], columns=DOSES[0])
    _, preset, config = engine.transform_dataframe(frame, config)
    sheet = dict(engine._fit_table(preset, config))
    assert sheet["IC50 (µM)"] == pytest.approx(fit["ic50"], rel=1e-12)


def test_cck8_says_when_the_ic50_was_not_reached():
    table = [[row[0], row[1], *row[2:5]] for row in DOSES]
    data = ok("analyze", {"preset": "cck8", "table": table, "figure": False,
                          "settings": {"preset_fit_ic50": True}})
    assert data["dose_response"]["ic50"] is None
    assert data["dose_response"]["ic50_text"] == ">1"
    text = data["analyses"][0]["methods_text"]
    assert "the IC50 is given as >1 µM" in text and "was estimated" not in text


def test_cck8_curve_without_an_ic50_does_not_claim_one():
    data = ok("analyze", {"preset": "cck8", "table": DOSES, "figure": False,
                          "settings": {"preset_dose_figure": "dose_response"}})
    text = data["analyses"][0]["methods_text"]
    assert "dose-response curve was drawn from a three-parameter" in text and "IC50" not in text


def test_cck8_without_a_fit_does_not_mention_an_ic50():
    data = ok("analyze", {"preset": "cck8", "table": DOSES, "figure": False})
    assert "dose_response" not in data
    assert "IC50" not in data["analyses"][0]["methods_text"]


def test_hand_picked_test_is_flagged():
    case = CASES["generic_three_groups"]
    data = ok("analyze", {"table": case["table"], "figure": False,
                          "settings": {"stats_method": "nonparametric"}})
    analysis = data["analyses"][0]
    assert analysis["chosen_by"] == "User"
    assert analysis["auto_would_run"] == "One-way ANOVA + Dunnett"
    assert any("set by hand" in warning for warning in data["warnings"])


def test_ratios_to_an_own_control_come_back_as_a_warning():
    table = [["Control", "Drug"], [1, 1.9], [1, 1.4], [1, 2.3]]
    data = ok("analyze", {"table": table, "figure": False})
    assert any("Every value of Control is 1." in warning for warning in data["warnings"])
    assert any("preset_wb_matched: true" in note for note in data["notes"])
    data = ok("analyze", {"table": table, "preset": "wb", "figure": False,
                          "settings": {"preset_wb_matched": True}})
    assert not any("Every value" in warning for warning in data["warnings"])
    assert not any("stats_method" in note for note in data["notes"])


def test_small_noisy_group_comes_back_as_a_warning():
    table = [["Control", "Low", "High"], [10.1, 11.0, 9.0], [9.2, 10.2, 14.5], [10.8, 11.6, 12.0],
             [9.7, 10.4, None], [10.5, 11.1, None], [9.9, 10.8, None]]
    data = ok("analyze", {"table": table, "figure": False})
    assert any(warning.startswith("High varies much more") for warning in data["warnings"])
    assert any('stats_method: "welch"' in note for note in data["notes"])


def test_too_few_values_is_a_clear_error():
    result = call("analyze", {"table": [["A", "B"], [1, 2], [1.2, 2.5]], "figure": False})
    assert result.is_error
    text = result.content[0].text
    assert "minimum 3" in text
    assert "Group 'A'" in text or "Group 'B'" in text
    assert "Optional next steps" in text
    assert "does not rewrite the table" in text


def test_cck8_preset_text_separates_ic50_from_group_tests():
    table = ok("list_presets")["presets"]["cck8"]["table"]
    assert "IC50 point estimate" in table
    assert "Blank is subtracted automatically" in table
    assert "independent biological replicates" in table


def test_unknown_setting_is_a_clear_error():
    result = call("analyze", {"table": CASES["generic_two_groups"]["table"],
                              "settings": {"no_such_thing": 1}, "figure": False})
    assert result.is_error
    assert "no_such_thing" in result.content[0].text


def test_figure_is_shown_saved_and_traceable(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Assay"
    sheet["A1"] = "notes"
    for row in CASES["generic_three_groups"]["table"]:
        sheet.append([None, *row])  # table in B2:D6
    path = tmp_path / "experiment.xlsx"
    book.save(path)

    figure = tmp_path / "result.png"
    result = call("analyze", {"file": str(path), "sheet": "Assay", "cell_range": "B2:D6",
                              "figure_path": str(figure)})
    assert not result.is_error, result.content[0].text
    assert [block.type for block in result.content] == ["text", "image"]
    data = result.structured_content
    assert data["source"] == {"source_workbook": "experiment.xlsx", "source_sheet": "Assay",
                              "source_range": "B2:D6"}
    assert data["fingerprint"] == CASES["generic_three_groups"]["fingerprint"]
    assert figure.is_file()

    info = ok("read_figure", {"path": str(figure)})
    assert info["fingerprint"] == data["fingerprint"]
    assert info["source_range"] == "B2:D6"
    checked = ok("verify_figure", {"figure": str(figure), "workbook": str(path)})
    assert checked["status"] == "match"
    found = ok("find_source", {"figure": str(figure), "folder": str(tmp_path)})
    assert found["count"] == 1

    again = call("analyze", {"file": str(path), "sheet": "Assay", "cell_range": "B2:D6",
                             "figure_path": str(figure)})
    assert again.is_error and "exists" in again.content[0].text


def test_redraw_changes_only_the_look(tmp_path):
    case = CASES["wb_labeled"]
    data = ok("analyze", {"preset": "wb", "table": case["table"], "figure": False})
    before = data["analyses"][0]["comparisons"]
    result = call("redraw", {"analysis_id": data["analysis_id"],
                             "look": {"chart_type": "box", "journal_palette": "nature",
                                      "title": "AKT"},
                             "figure_path": str(tmp_path / "wb.svg")})
    assert not result.is_error, result.content[0].text
    redrawn = result.structured_content
    assert redrawn["look"]["chart_type"] == "box"
    assert (tmp_path / "wb_p-AKT.svg").is_file()
    assert any(block.type == "image" for block in result.content)
    stored = mcp_server._STORE[data["analysis_id"]]["result"].analyses[0]
    assert [p.p_value for p in stored.stats.pairs] == [p["p_value"] for p in before]

    refused = call("redraw", {"analysis_id": data["analysis_id"],
                              "look": {"stats_method": "welch"}})
    assert refused.is_error and "analyze" in refused.content[0].text


def test_data_check_and_csv(tmp_path):
    path = tmp_path / "copy.csv"
    path.write_text("Control,Treated\n1.10,1.10\n1.32,1.32\n0.97,0.97\n1.21,1.21\n", "utf-8")
    data = ok("data_check", {"file": str(path)})
    assert data["count"] >= 1
    assert data["findings"][0]["level"] == "warning"
    analyzed = ok("analyze", {"file": str(path), "figure": False})
    assert any(warning.startswith("Data check:") for warning in analyzed["warnings"])
    assert analyzed["source"]["source_workbook"] == "copy.csv"


def test_elisa_needs_standards():
    result = call("analyze", {"preset": "elisa", "table": CASES["elisa_four_pl"]["table"]})
    assert result.is_error and "standards" in result.content[0].text


def test_stdout_stays_clean(capsys):
    ok("analyze", {"table": CASES["generic_two_groups"]["table"], "figure": False})
    assert capsys.readouterr().out == ""


def test_ldh_preset_notes_the_guessed_release_columns():
    table = [["Spontaneous", "Drug", "Maximum"], [0.21, 0.46, 1.23], [0.22, 0.50, 1.25],
             [0.21, 0.47, 1.22]]
    data = ok("analyze", {"table": table, "preset": "ldh", "figure": False})
    analysis = data["analyses"][0]
    assert [group["name"] for group in analysis["groups"]] == ["Spontaneous", "Drug"]
    assert "maximum release" in analysis["methods_text"]
    assert any("Maximum release taken as 'Maximum'" in note for note in data["notes"])


def test_list_presets_states_supported_and_unsupported_boundaries():
    data = ok("list_presets")
    supported = " ".join(data["supported"]).lower()
    unsupported = " ".join(data["unsupported"]).lower()
    assert "paired or unpaired" in supported
    assert "two-way" in supported
    assert "western blot" in supported
    assert "qpcr" in supported
    assert "ic50" in supported
    assert "elisa" in supported
    assert "ldh" in supported
    assert "luciferase" in supported
    assert "migration" in supported
    assert "fisher" in unsupported or "contingency" in unsupported
    assert "kaplan" in supported or "log-rank" in supported
    assert "cox" in unsupported
    assert "correlation" in unsupported
    assert "three-factor" in unsupported
    assert "repeated-measures" in unsupported
    assert "superplot" in supported
    assert "superplot" not in unsupported
    assert "kaplan" not in unsupported and "log-rank" not in unsupported


def test_instructions_state_the_two_step_scope_rule():
    text = mcp_server._instructions("file")
    assert "within the supported scope listed by list_presets, XSTARS must compute it" in text
    assert "first say that XSTARS does not support it" in text
    assert "labeled as not an XSTARS calculation" in text
    assert "Do not compute those P values yourself" in text


def test_option_help_covers_paired_comparisons_and_posthoc():
    stats = ok("list_presets")["settings"]["statistics"]
    paired = stats["paired"]
    comparisons = stats["comparisons"]
    posthoc = stats["posthoc"]
    assert "same subject, batch or experiment day" in paired
    assert "preset_wb_matched" in paired
    assert "instead of paired" in paired
    assert "auto" in comparisons and "vs_control" in comparisons and "all_pairs" in comparisons
    assert "no uncorrected option" in comparisons
    assert "omnibus test with 3 or more groups" in posthoc
    assert "Dunnett" in posthoc and "Tukey" in posthoc
    assert "Dunnett T3" in posthoc and "Games-Howell" in posthoc
    assert "Dunn" in posthoc and "Holm" in posthoc
    assert "k-1" in posthoc
    assert "not for every pair" in posthoc


def test_instructions_freeze_c_arm_statistical_rules():
    text = mcp_server._instructions("both")
    assert "Leave stats_method and posthoc on auto" in text
    assert "paired is true only when the same subject, batch or experiment day" in text
    assert "comparisons chooses which pairs are tested" in text
    assert "posthoc is the correction used after an omnibus test" in text
    assert "Control-only comparisons are corrected for those k-1 comparisons" in text
    assert "copy analysis_id and fingerprint from that XSTARS result" in text
    assert "must not carry an XSTARS analysis_id" in text
    assert "fingerprint plus the original table is the check across processes" in text


def _p_values_from_saved(analysis_id: str) -> list[float]:
    """P values stored for *analysis_id* while this server process is running."""
    record = mcp_server._recall(analysis_id)
    values: list[float] = []
    for analysis in record["result"].analyses:
        stats = analysis.stats
        if stats.omnibus_p is not None:
            values.append(float(stats.omnibus_p))
        values.extend(float(pair.p_value) for pair in stats.pairs if pair.p_value is not None)
        grouped = getattr(stats, "grouped", None)
        if grouped is None:
            continue
        for row in grouped.effects:
            if row.p is not None:
                values.append(float(row.p))
        if grouped.residual is not None and grouped.residual.p is not None:
            values.append(float(grouped.residual.p))
        for item in grouped.within:
            values.extend(float(pair.p_value) for pair in item.pairs if pair.p_value is not None)
        values.extend(float(pair.p_value) for pair in grouped.between if pair.p_value is not None)
    return values


def _answer_p_values_match(answer_p_values: list[float], saved_p_values: list[float]) -> bool:
    return all(
        any(answer == pytest.approx(saved) for saved in saved_p_values)
        for answer in answer_p_values
    )


def test_saved_result_p_values_can_be_matched_by_analysis_id():
    case = CASES["generic_three_groups"]
    data = ok("analyze", {"table": case["table"], "figure": False})
    assert data["analysis_id"]
    assert data["fingerprint"] == case["fingerprint"]
    assert data["fingerprint"] == api.fingerprint(case["table"])

    saved = _p_values_from_saved(data["analysis_id"])
    reported = [pair["p_value"] for pair in data["analyses"][0]["comparisons"]]
    if data["analyses"][0]["omnibus"] is not None:
        reported.append(data["analyses"][0]["omnibus"]["p_value"])
    assert reported
    assert _answer_p_values_match(reported, saved)
    assert not _answer_p_values_match([0.123456789], saved)

    grouped = CASES["grouped_two_way"]
    grouped_data = ok("analyze", {"table": grouped["table"], "settings": grouped["options"],
                                  "figure": False})
    grouped_saved = _p_values_from_saved(grouped_data["analysis_id"])
    grouped_reported = [row["p_value"] for row in grouped_data["analyses"][0]["grouped"]["anova"]
                        if row["p_value"] is not None]
    assert grouped_reported
    assert _answer_p_values_match(grouped_reported, grouped_saved)
    assert grouped_data["fingerprint"] == api.fingerprint(grouped["table"])
