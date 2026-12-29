"""The MCP server's Excel tools write what the ribbon writes, and never over anything."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import matplotlib
import pytest

matplotlib.use("Agg")

pytest.importorskip("mcp", reason="the MCP server needs the optional mcp package")
pytest.importorskip("xlwings", reason="the ribbon code needs xlwings")

from mcp import Client  # noqa: E402

from tests.fake_excel import LAST_COLUMN, excel  # noqa: E402
from xstars import api, artifacts, main, mcp_excel, mcp_server  # noqa: E402
from xstars.application.contracts import cell_to_a1  # noqa: E402
from xstars.config import ExperimentPreset, PrismConfig  # noqa: E402
from xstars.fingerprint import data_fingerprint  # noqa: E402

PLAIN = [["Control", "Drug A", "Drug B"], [1.0, 1.9, 2.6], [1.1, 2.1, 2.9], [0.9, 1.8, 3.1],
         [1.05, 2.2, 2.7]]
WB = mcp_server._PRESETS["wb"]["example"]
QPCR = mcp_server._PRESETS["qpcr"]["example"]
CCK8 = mcp_server._PRESETS["cck8"]["example"]
LDH = mcp_server._PRESETS["ldh"]["example"]
LUCIFERASE = mcp_server._PRESETS["luciferase"]["example"]
MIGRATION = mcp_server._PRESETS["migration"]["example"]
GROUPED = mcp_server._PRESETS["none"]["grouped_example"]
BOOK = "/Users/me/data/demo.xlsx"


@pytest.fixture(autouse=True)
def _tools(tmp_path):
    mcp_server.configure("both")
    with patch.object(artifacts, "save_artifact"):
        yield
    mcp_server.configure("file")


@pytest.fixture
def xl():
    app = excel(BOOK, "/Users/me/data/other.xlsx", sheets=("Sheet1", "Data 2"))
    with patch.object(mcp_excel, "_xlwings", return_value=app):
        yield app


def call(name, arguments=None):
    async def run():
        async with Client(mcp_server.server) as client:
            return await client.call_tool(name, arguments or {})

    return asyncio.run(run())


def ok(name, arguments=None):
    result = call(name, arguments)
    assert not result.is_error, result.content[0].text
    return result.structured_content


def refused(name, arguments=None) -> str:
    result = call(name, arguments)
    assert result.is_error
    return result.content[0].text


def names():
    async def run():
        async with Client(mcp_server.server) as client:
            return {tool.name: tool for tool in (await client.list_tools()).tools}

    return asyncio.run(run())


def _sheet_with(xl, rows, row=2, column=2):
    book = xl.apps.active.books.active
    book.selection = book.sheets[0].put(rows, row, column)
    return book, book.sheets[0]


def test_mode_chooses_the_tools():
    shared = {"list_presets", "redraw", "read_figure", "verify_figure", "find_source"}
    files = {"analyze", "data_check"}
    in_excel = {"excel_workbooks", "excel_read", "excel_analyze", "excel_data_check"}
    for mode, expected in (("both", shared | files | in_excel), ("file", shared | files),
                           ("excel", shared | in_excel), ("both", shared | files | in_excel)):
        mcp_server.configure(mode)
        assert set(names()) == expected
        text = mcp_server.server.instructions
        assert ("`excel_analyze`" in text) is (mode != "file")
        assert ("`analyze`" in text) is (mode != "excel")
        assert "independent biological replicates" in text
        assert "within the supported scope listed by list_presets" in text
        assert "copy analysis_id and fingerprint from that XSTARS result" in text
    writer = names()["excel_analyze"].annotations
    assert writer.read_only_hint is False and writer.destructive_hint is False


@pytest.mark.parametrize(
    ("rows", "preset", "settings"),
    [
        (PLAIN, "none", {}),
        (PLAIN, "none", {"paired": True, "posthoc": "holm"}),
        (GROUPED, "none", {"grouped_chart": True}),
        (WB, "wb", {}),
        (QPCR, "qpcr", {}),
        (CCK8, "cck8", {"preset_dose_figure": "both", "preset_fit_ic50": True}),
        (LDH, "ldh", {}),
        (LUCIFERASE, "luciferase", {}),
        (MIGRATION, "migration", {"preset_count_readout": "relative"}),
    ],
    ids=["groups", "paired", "grouped", "wb", "qpcr", "cck8", "ldh", "luciferase",
         "migration"],
)
def test_the_sheet_ends_up_as_after_the_ribbon_button(xl, rows, preset, settings):
    book, sheet = _sheet_with(xl, rows)
    got = ok("excel_analyze", {"preset": preset, "settings": settings})

    ribbon = excel(BOOK)
    other, expected = _sheet_with(ribbon, rows)
    config, *_ = api._resolve_settings(rows, preset, None, settings)
    config.data_sha256 = ""

    class Dialog:
        def __init__(self, *_args, **_kwargs):
            pass

        def show(self):
            return config

    kind = ExperimentPreset(preset)
    with (patch.object(main, "SettingsDialog", Dialog),
          patch.object(main.PrismConfig, "load", return_value=PrismConfig())):
        if kind is ExperimentPreset.NONE:
            main._run_impl(other)
        else:
            main._run_preset_impl(other, kind)

    assert len(expected.pictures) >= 1
    assert sheet.cells == expected.cells
    assert [(p.name, p.left, p.top, p.width, p.height) for p in sheet.pictures] == [
        (p.name, p.left, p.top, p.width, p.height) for p in expected.pictures]
    assert book.app.status_bar == other.app.status_bar[: mcp_excel.STATUS_LIMIT]
    assert got["written"]["pictures"] == [p.name for p in sheet.pictures]
    assert got["fingerprint"] == data_fingerprint(rows)


def test_elisa_reads_the_standards_beside_the_samples(xl):
    example = mcp_server._PRESETS["elisa"]
    book, sheet = _sheet_with(xl, example["example"], row=1, column=1)
    sheet.put(example["standards_example"], 1, 5)
    assert "standards_range" in refused("excel_analyze", {"preset": "elisa"})
    with patch.object(main, "_register_artifact_best_effort") as register:
        got = ok("excel_analyze", {"preset": "elisa", "cell_range": "A1:B4",
                                   "standards_range": "E1:L2"})
    plain = ok("analyze", {"preset": "elisa", "table": example["example"],
                           "standards": example["standards_example"]})
    assert got["analyses"][0]["comparisons"] == plain["analyses"][0]["comparisons"]
    assert got["standard_curve"] == plain["standard_curve"]
    assert got["written"]["start_cell"] == "A7" and len(got["written"]["pictures"]) == 2
    samples, curve = (entry.args[5] for entry in register.call_args_list)
    assert (samples.source_range, curve.source_range) == ("A1:B4", "E1:L2")
    assert samples.data_sha256 == data_fingerprint(example["example"])
    assert curve.data_sha256 == data_fingerprint(example["standards_example"])
    assert ["Standard Curve Results"] == [
        v for v in sheet.cells.values() if v == "Standard Curve Results"]


def test_cck8_returns_the_same_fit_as_the_file_tool(xl):
    settings = {"preset_fit_ic50": True}
    _sheet_with(xl, CCK8)
    got = ok("excel_analyze", {"preset": "cck8", "settings": settings})
    plain = ok("analyze", {"preset": "cck8", "table": CCK8, "settings": settings})
    assert got["dose_response"]["ic50"] > 0
    assert got["dose_response"] == plain["dose_response"]


def test_same_numbers_as_the_file_tool_and_a_redraw(xl):
    _sheet_with(xl, PLAIN)
    got = ok("excel_analyze")
    plain = ok("analyze", {"table": PLAIN})
    assert got["analyses"] == plain["analyses"]
    assert got["fingerprint"] == plain["fingerprint"]
    assert got["source"] == {"source_workbook": "demo.xlsx", "source_sheet": "Sheet1",
                             "source_range": "B2:D6"}
    assert got["written"] == {"workbook": "demo.xlsx", "sheet": "Sheet1", "start_cell": "B9",
                              "pictures": ["XSTARS_Plot_1"], "saved": False}
    assert any("has not been saved" in note for note in got["notes"])
    assert ok("redraw", {"analysis_id": got["analysis_id"], "look": {"chart_type": "violin"}})


def test_nothing_is_overwritten_or_covered(xl):
    _book, sheet = _sheet_with(xl, PLAIN)
    sheet.cells[(30, 3)] = "my notes"
    before = dict(sheet.cells)
    text = refused("excel_analyze")
    assert "Nothing was written" in text and "C30" in text and "'B32'" in text
    assert sheet.cells == before and not sheet.pictures

    got = ok("excel_analyze", {"output_cell": "B32"})
    assert got["written"]["start_cell"] == "B32"
    assert {key: sheet.cells[key] for key in before} == before

    # A second run finds the first one's figure and tables in the way.
    count = len(sheet.pictures)
    free = refused("excel_analyze").rpartition("output_cell '")[2].partition("'")[0]
    assert len(sheet.pictures) == count
    second = ok("excel_analyze", {"output_cell": free})
    assert second["written"]["pictures"] == ["XSTARS_Plot_2"]
    first, last = sheet.pictures
    assert last.top >= first.top + first.height


def test_a_picture_alone_blocks_the_place(xl):
    from types import SimpleNamespace

    _book, sheet = _sheet_with(xl, PLAIN)
    sheet.charts.append(SimpleNamespace(name="Chart 1", left=100, top=200, width=300, height=200))
    text = refused("excel_analyze")
    assert "'Chart 1'" in text
    # 400 pt plus the gap: row 29 starts at 420 pt.
    assert "'B29'" in text
    sheet.charts[0].left = 5000
    assert ok("excel_analyze")


def test_a_picture_over_many_narrow_columns_is_checked_to_its_edge(xl):
    _book, sheet = _sheet_with(xl, PLAIN)
    sheet.column_width = 1.0
    sheet.cells[(30, 120)] = "my notes"
    assert "has content" in refused("excel_analyze")
    assert not sheet.pictures


def test_results_at_the_right_edge_of_the_sheet(xl):
    _book, sheet = _sheet_with(xl, PLAIN)
    text = refused("excel_analyze", {"output_cell": "XFD1"})
    assert "do not fit" in text and not sheet.pictures
    ok("excel_analyze", {"output_cell": "A20"})
    width = max(column for row, column in sheet.cells if row >= 20)
    edge = cell_to_a1(1, LAST_COLUMN - width + 1)
    assert ok("excel_analyze", {"output_cell": edge})["written"]["start_cell"] == edge


def test_a_repeated_target_gets_its_own_picture(xl):
    _book, sheet = _sheet_with(xl, WB)
    ok("excel_analyze", {"preset": "wb"})
    got = ok("excel_analyze", {"preset": "wb", "output_cell": "AA2"})
    assert got["written"]["pictures"] == ["XSTARS_Plot_p-AKT_2"]


def test_a_protected_sheet_is_left_alone(xl):
    _book, sheet = _sheet_with(xl, PLAIN)
    before = dict(sheet.cells)
    with patch.object(mcp_excel, "_is_protected", return_value=True):
        assert "protected" in refused("excel_analyze")
    assert sheet.cells == before


def test_a_failure_while_writing_says_so(xl):
    _sheet_with(xl, PLAIN)
    with patch.object(main, "_execute_analysis_writeback", side_effect=RuntimeError("disk full")):
        text = refused("excel_analyze")
    assert "partly written" in text and "disk full" in text


def test_choosing_the_table(xl):
    book, sheet = _sheet_with(xl, PLAIN)
    other = book.sheets[1]
    other.put(WB, 1, 1)
    assert ok("excel_data_check")["range"] == "B2:D6"
    # Whole columns: only the used rows.
    book.selection = sheet.range((1, 2), (1048576, 4))
    assert ok("excel_data_check")["range"] == "B2:D6"
    assert ok("excel_data_check", {"sheet": "Data 2", "cell_range": "$A$1:$C$7"})["sheet"] == "Data 2"
    assert "No sheet 'Nope'" in refused("excel_data_check", {"sheet": "Nope", "cell_range": "A1:B4"})
    assert "Give cell_range" in refused("excel_analyze", {"sheet": "Data 2"})
    assert "not the workbook in front" in refused("excel_analyze", {"workbook": "other.xlsx"})
    assert "Open workbooks: 'demo.xlsx', 'other.xlsx'" in refused(
        "excel_analyze", {"workbook": "gone.xlsx"})
    book.selection = sheet.range((2, 2))
    assert "Only Sheet1!B2 is selected" in refused("excel_analyze")
    book.selection = None
    assert "No cells are selected" in refused("excel_analyze")
    assert "is empty" in refused("excel_analyze", {"cell_range": "H40:K50"})
    assert "not a cell" in refused("excel_analyze", {"cell_range": "B2:D6", "output_cell": "here"})


def test_workbooks_and_read(xl):
    book, sheet = _sheet_with(xl, PLAIN)
    data = ok("excel_workbooks")
    assert data["active"] == {"workbook": "demo.xlsx", "sheet": "Sheet1", "selection": "B2:D6"}
    assert [item["workbook"] for item in data["workbooks"]] == ["demo.xlsx", "other.xlsx"]
    assert "/Users/me" not in json.dumps(data)
    assert ok("excel_read")["rows"] == PLAIN
    # One selected cell: the used area.
    book.selection = sheet.range((3, 3))
    assert ok("excel_read")["range"] == "B2:D6"
    sheet.cells[(3, 6)] = datetime(2026, 12, 1)
    assert ok("excel_read", {"cell_range": "F3"})["rows"] == [["2026-12-01"]]
    with patch.object(mcp_excel, "MAX_READ_CELLS", 6):
        data = ok("excel_read", {"cell_range": "B2:D6"})
    assert data["truncated"] and data["range"] == "B2:D3"


def test_dates_as_labels_keep_the_ribbon_fingerprint(xl):
    rows = [[GROUPED[0][0], *GROUPED[0][1:]]] + [
        [datetime(2026, 12, 1 if row[0] == "Day 1" else 3), *row[1:]] for row in GROUPED[1:]]
    _sheet_with(xl, rows)
    got = ok("excel_analyze", {"settings": {"grouped_chart": True}})
    assert got["fingerprint"] == data_fingerprint(rows)
    assert got["analyses"][0]["grouped"]["clusters"] == ["2026-12-01", "2026-12-03"]


def test_large_tables_are_not_cut_off(xl):
    rows = [["A", "B"]] + [[1 + i % 7 * 0.1, 2 + i % 5 * 0.1] for i in range(400)]
    _sheet_with(xl, rows)
    assert ok("excel_analyze")["analyses"][0]["groups"][0]["n"] == 400


def test_excel_problems_are_told_plainly(xl):
    assert "No cells" not in refused("excel_analyze", {"cell_range": "A1:B3"})
    app = xl.apps.active

    class com_error(Exception):
        hresult = -2147418111

    _sheet_with(xl, PLAIN)
    app.error = com_error("rejected")
    assert "press Esc" in refused("excel_analyze")
    command_error = type("CommandError", (Exception,), {
        "__module__": "appscript.reference", "errornumber": -1743})
    app.error = command_error()
    assert "Privacy & Security > Automation" in refused("excel_analyze")
    app.error = None
    app.books.clear()
    assert "No workbook is open" in refused("excel_workbooks")
    xl.apps.clear()
    assert "Excel is not running" in refused("excel_analyze")


def test_unsaved_workbook_has_no_source_name():
    app = excel("Book1")
    _sheet_with(app, PLAIN)
    with patch.object(mcp_excel, "_xlwings", return_value=app):
        got = ok("excel_analyze")
        assert got["source"]["source_workbook"] == ""
        with patch.object(mcp_excel.sys, "platform", "darwin"):
            again = ok("excel_analyze", {"output_cell": "Z2"})
    assert any("Export Image" in note for note in again["notes"])


def test_main_module_loads_without_tkinter():
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['tkinter'] = None\n"
        "import xstars.main as m\n"
        "try: m.SettingsDialog()\n"
        "except RuntimeError as exc: assert 'tkinter' in str(exc)\n"
        "else: raise SystemExit(1)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1])
