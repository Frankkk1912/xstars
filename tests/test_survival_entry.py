"""Excel, WPS and MCP entry for Kaplan–Meier survival analysis."""

from __future__ import annotations

from pathlib import Path

import pytest

from xstars.api import PRESETS, analyze, analyze_survival
from xstars.application.analysis import analyze_survival_rows
from xstars.application.contracts import (
    MAX_SELECTION_COLUMNS,
    MAX_SELECTION_ROWS,
    Command,
    SelectionPayload,
)
from xstars.config import ANALYSIS_VERSION, PrismConfig
from xstars.survival import COX_UNSUPPORTED
from xstars.survival_dialog import describe_survival_table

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


def test_presets_include_survival_and_keep_analysis_version():
    assert "survival" in PRESETS
    assert ANALYSIS_VERSION == "1.8"
    assert Command.SURVIVAL.value == "run_survival"
    assert MAX_SELECTION_ROWS == 200
    assert MAX_SELECTION_COLUMNS == 200


def test_dialog_describes_long_and_prism_tables():
    config = PrismConfig()
    long_text = describe_survival_table(TWO_GROUP, config)
    wide_text = describe_survival_table(PRISM_WIDE, config)
    assert "Long table" in long_text
    assert "Prism survival table" in wide_text
    assert "Drug: n=6" in long_text
    assert "Control: n=6" in wide_text


def test_writeback_plan_from_a_survival_selection():
    result = analyze_survival_rows(
        TWO_GROUP, PrismConfig(), output_start_cell="A16",
    )
    assert result.figure is not None
    assert result.writeback_plan.images
    titles = [table.values[0][0] for table in result.writeback_plan.tables if table.values]
    assert "Survival subjects" in titles
    assert result.stats_result.p_value == pytest.approx(
        analyze_survival(TWO_GROUP, plot=False).stats.p_value
    )


def test_wps_selection_limit_still_rejects_201_rows():
    rows = [["Time", "Event", "Group"]] + [[i + 1, 1, "A" if i % 2 == 0 else "B"] for i in range(201)]
    with pytest.raises(Exception, match="too many rows"):
        SelectionPayload.from_dict({
            "version": "1.0", "sheet": "Sheet1", "address": "$A$1:$C$202",
            "values": rows,
        })


def test_cox_stays_unsupported_on_the_public_entry():
    with pytest.raises(ValueError, match="Cox"):
        analyze_survival(TWO_GROUP, survival_cox=True, plot=False)
    with pytest.raises(ValueError, match="Cox"):
        analyze(TWO_GROUP, "survival", survival_test="cox", plot=False)
    assert "Cox" in COX_UNSUPPORTED


def test_existing_two_group_numbers_are_untouched(two_group_normal):
    result = analyze(two_group_normal, plot=False)
    assert result.preset == "none"
    assert ANALYSIS_VERSION == "1.8"


def test_ribbon_and_wps_name_the_survival_command():
    root = Path(__file__).resolve().parents[1]
    assert 'id="run_survival"' in (root / "ribbon/customUI14.xml").read_text("utf-8")
    assert 'id="xstarsSurvival"' in (root / "wps-addon/ribbon.xml").read_text("utf-8")
    assert 'xstarsSurvival: "run_survival"' in (root / "wps-addon/main.js").read_text("utf-8")


def _mcp_ok(name: str, arguments: dict | None = None) -> dict:
    import asyncio

    pytest.importorskip("mcp", reason="the MCP server needs the optional mcp package")
    from mcp import Client
    from xstars import mcp_server

    async def run():
        async with Client(mcp_server.server) as client:
            return await client.call_tool(name, arguments or {})

    result = asyncio.run(run())
    assert not result.is_error, result.content[0].text
    return result.structured_content


def test_list_presets_documents_survival_tables_and_cox():
    data = _mcp_ok("list_presets")
    survival = data["presets"]["survival"]
    assert "Time, Event and Group" in survival["table"]
    assert "Prism survival" in survival["table"]
    assert "Cox" in survival["table"]
    assert data["settings"]["preset"]["survival_test"] == ["logrank", "gehan_breslow_wilcoxon"]
    assert data["analysis_version"] == "1.8"


def test_mcp_analyze_long_and_prism_tables_match():
    long = _mcp_ok("analyze", {"preset": "survival", "table": TWO_GROUP, "figure": False})
    wide = _mcp_ok("analyze", {"preset": "survival", "table": PRISM_WIDE, "figure": False})
    assert long["preset"] == "survival"
    assert long["analysis_id"]
    assert long["fingerprint"]
    left = long["analyses"][0]
    right = wide["analyses"][0]
    assert left["p_value"] == pytest.approx(right["p_value"])
    names = {group["name"]: group for group in left["groups"]}
    assert names["Drug"]["n"] == 6
    assert names["Drug"]["events"] == 4
    assert names["Control"]["censored"] == 2
    assert "median" in names["Drug"]
    assert left["hazard_ratios"]["logrank_hr"]
    assert left["hazard_ratios"]["mantel_haenszel_hr"]
    assert left["p_value"] == pytest.approx(
        analyze_survival(TWO_GROUP, plot=False).stats.p_value
    )


def test_mcp_cox_request_is_refused():
    import asyncio

    pytest.importorskip("mcp", reason="the MCP server needs the optional mcp package")
    from mcp import Client
    from xstars import mcp_server

    async def run():
        async with Client(mcp_server.server) as client:
            return await client.call_tool(
                "analyze",
                {"preset": "survival", "table": TWO_GROUP, "figure": False,
                 "settings": {"survival_cox": True}},
            )

    result = asyncio.run(run())
    assert result.is_error
    assert "Cox" in result.content[0].text
