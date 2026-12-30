"""Excel, WPS and MCP entry for Kaplan–Meier survival analysis."""

from __future__ import annotations

from dataclasses import replace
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
from xstars.artifacts import ArtifactIdentity, RendererKind, build_payload, rebuild_figure
from xstars.config import ANALYSIS_VERSION, ExperimentPreset, PrismConfig, ViabilityReadout
from xstars.survival import COX_UNSUPPORTED, rebuild_survival_figure, run_survival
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


def _writeback_titles_and_stats_header(result):
    titles = [table.values[0][0] for table in result.writeback_plan.tables if table.values]
    stats_header = next(
        table.values[0]
        for table in result.writeback_plan.tables
        if table.values and table.values[0] and "p-value" in str(table.values[0]).lower()
    )
    return titles, stats_header


@pytest.mark.parametrize(
    "preset",
    [ExperimentPreset.QPCR, ExperimentPreset.CCK8, ExperimentPreset.SUPERPLOT],
)
def test_survival_writeback_does_not_inherit_the_previous_preset(preset):
    config = replace(
        PrismConfig(),
        experiment_preset=preset,
        preset_control_group="Control",
        preset_blank_group="Blank",
        preset_readout=ViabilityReadout.VIABILITY,
    )
    result = analyze_survival_rows(TWO_GROUP, config, output_start_cell="A16")
    titles, stats_header = _writeback_titles_and_stats_header(result)
    assert result.render_config.experiment_preset is ExperimentPreset.NONE
    assert "Survival subjects" in titles
    assert all("2^-ΔΔCt" not in str(title) for title in titles)
    assert all("Viability" not in str(title) for title in titles)
    assert "p-value" in stats_header
    assert "p-value(−ΔΔCt)" not in stats_header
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


def _coded_table(event_code: int, censor_code: int) -> list[list]:
    return [TWO_GROUP[0]] + [
        [row[0], event_code if row[1] == 1 else censor_code, row[2]]
        for row in TWO_GROUP[1:]
    ]


@pytest.mark.parametrize(
    ("event_code", "censor_code"),
    [(2, 1), (0, 1), (2, 0)],
)
def test_export_rebuild_uses_stored_recoded_events(event_code, censor_code):
    rows = _coded_table(event_code, censor_code)
    config = PrismConfig(survival_event_code=event_code, survival_censor_code=censor_code)
    parsed, original, _figure, config = run_survival(rows, config, plot=False)
    stored = [list(parsed.frame().columns)] + parsed.frame().values.tolist()
    rebuilt = rebuild_survival_figure(stored, config)
    try:
        _parsed, again, _fig, _cfg = run_survival(
            stored, PrismConfig(survival_event_code=1, survival_censor_code=0), plot=False,
        )
        assert [curve.events for curve in again.curves] == [curve.events for curve in original.curves]
        assert again.p_value == pytest.approx(original.p_value)
        from xstars.provenance import provenance_of

        info = provenance_of(rebuilt)
        assert info is not None
        assert info["censor_code"] == f"{event_code}=event,{censor_code}=censored"
    finally:
        import matplotlib.pyplot as plt

        plt.close(rebuilt)

    identity = ArtifactIdentity(workbook="path:/tmp/surv.xlsx", sheet="Sheet1", picture="XSTARS_Plot_1")
    payload = build_payload(
        identity, parsed.frame(), config, renderer_kind=RendererKind.SURVIVAL,
    )
    figure = rebuild_figure(payload)
    try:
        assert figure.axes
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)


def test_prompted_survival_rows_keep_sheet_headers_and_values():
    pytest.importorskip("xlwings")
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import pandas as pd

    from xstars import main

    sheet_rows = [
        ["Time", "Drug", None],
        [6, 1, None],
        [4, None, 1],
        [5, None, 0],
        [7, 0, None],
        [9, 1, None],
        [12, None, 1],
    ]
    rewritten = pd.DataFrame(
        [row[1:] for row in sheet_rows[1:]],
        columns=["Drug", "Unnamed: 2"],
    )
    selection = MagicMock()
    selection.value = sheet_rows
    selection.rows.count = len(sheet_rows)
    selection.columns.count = 3
    selection.sheet.name = "Sheet1"
    selection.address = "$A$1:$C$7"
    selection.row = 1
    selection.column = 1

    book = SimpleNamespace(sheets=SimpleNamespace(active=MagicMock()), app=MagicMock())
    seen: dict[str, list] = {}

    class Dialog:
        def __init__(self, rows, **_kwargs):
            seen["rows"] = rows

        def show(self):
            return None

    with (
        patch.object(main, "_read_valid_selection", return_value=None),
        patch.object(main, "_prompt_data_range", return_value=selection) as prompt,
        patch.object(main, "SurvivalDialog", Dialog, create=True),
        patch("xstars.survival_dialog.SurvivalDialog", Dialog),
    ):
        def capture_prompt(*_args, raw_frames=None, **_kwargs):
            if raw_frames is not None:
                raw_frames[id(selection)] = rewritten
            return selection

        prompt.side_effect = capture_prompt
        main._run_survival_impl(book)

    assert seen["rows"][0] == ["Time", "Drug", None]
    assert seen["rows"][1] == [6, 1, None]
    assert main._range_rows(selection) == sheet_rows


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
