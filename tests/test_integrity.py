"""Data check: repeated groups and values are listed, statistics untouched."""

import json
from pathlib import Path

import pandas as pd
import pytest

from xstars.integrity import NOTE, WARNING, check_frame, check_groups, summary

CASES = json.loads((Path(__file__).parent / "data" / "integrity_cases.json").read_text("utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_cases(case):
    found = [[f.kind, f.level, list(f.groups)] for f in check_groups(case["groups"])]
    assert found == case["expect"]


def test_text_names_groups_constant_and_rows():
    offset, = check_groups({"A": [1.23, 1.41, 1.08], "B": [1.73, 1.91, 1.58]})
    assert offset.text == "B = A + 0.5 in every row."
    assert offset.rows == (1, 2, 3)
    scaled, = check_groups({"A": [1.23, 1.41, 1.08, 1.37], "B": [1.62, 1.86, 1.43, 1.81]})
    assert scaled.text.startswith("B = A × 1.3") and scaled.text.endswith("(after rounding).")
    rows, = check_groups({"A": [0.452, 0.431, 0.467, 0.431], "B": [0.612, 0.588, 0.634, 0.588],
                          "C": [0.812, 0.790, 0.835, 0.790]})
    assert rows.rows == (2, 4)


def test_frame_and_summary():
    frame = pd.DataFrame({"Ctrl": [0.452, 0.431, 0.467], "Drug": [0.452, 0.431, 0.467]})
    found = check_frame(frame)
    assert [f.level for f in found] == [WARNING]
    assert summary(found) == "Data check: 1 warning"
    assert summary([]) == "Data check: no repeated groups or values found"
    assert NOTE in {f.level for f in check_groups({"A": [5.12, 5.12, 5.12, 6.4, 7.03]})}


def test_random_data_stays_quiet():
    import numpy as np

    rng = np.random.default_rng(7)
    hits = 0
    for _ in range(2000):
        n = int(rng.integers(3, 9))
        groups = {f"G{g}": np.round(rng.normal(1 + g * 0.3, 0.15, n), 3) for g in range(4)}
        hits += bool(check_groups(groups))
    assert hits <= 4  # 3 decimals, 4 groups of n = 3-8: under 0.2% false alarms


# --- the Data Check tool ---------------------------------------------------

PASTED = [["Control", "Drug L", "Drug H"],
          [0.452, 0.612, 0.612], [0.431, 0.588, 0.588], [0.467, 0.634, 0.634], [0.449, 0.601, 0.601]]
CLEAN = [row[:2] + [v] for row, v in zip(PASTED, ["Drug H", 0.812, 0.790, 0.835, 0.774])]


def test_report_lists_findings_and_says_nothing_changed():
    from xstars.integrity import report

    assert report([]) == "Data check: no repeated groups or values found."
    text = report(check_groups({"A": [1.23, 1.41, 1.08], "B": [1.73, 1.91, 1.58]}))
    assert text.splitlines() == [
        "Data check: 1 warning", "", "! B = A + 0.5 in every row.", "",
        "Compare these with your records. Nothing was changed."]


def test_header_only_duplicate_headers_return_no_findings():
    from xstars import api

    assert api.data_check([["Control", "Control"]]) == []
    assert api.data_check([["Control", "Drug"]]) == []


def test_api_data_check_skips_the_label_column():
    from xstars import api
    from xstars.contract import load_cases

    assert [f.kind for f in api.data_check(PASTED)] == ["identical"]
    assert api.data_check(CLEAN) == []
    assert api.data_check(load_cases("analysis")["cases"][2]["table"]) == []


def test_an_analysis_does_not_run_the_check():
    from xstars import api
    from xstars.application.analysis import analyze_selection
    from xstars.application.contracts import SelectionPayload
    from xstars.config import PrismConfig

    result = analyze_selection(
        SelectionPayload(sheet="Sheet1", address="A1:C5", values=PASTED),
        PrismConfig(), output_start_cell="A8")
    cells = [str(cell) for table in result.writeback_plan.tables for row in table.values for cell in row]
    assert not any("Data check" in cell for cell in cells)
    assert "Data check" not in result.writeback_plan.status_message
    assert "data_check" not in api.analyze(PASTED, plot=False).analyses[0].provenance


def test_wps_worker_reports_and_writes_nothing(tmp_path):
    from xstars.application.worker import execute_request

    def run(table):
        return execute_request(
            {"version": "1.0", "command": "run_data_check",
             "selection": {"version": "1.0", "sheet": "Sheet1", "address": "$A$1:$C$5",
                           "values": table},
             "config": {}, "cancelPath": str((tmp_path / "cancel").resolve())},
            tmp_path)

    flagged = run(PASTED)
    assert flagged["ok"] and flagged["message"].startswith("Data check: 1 warning")
    assert flagged["findings"][0]["kind"] == "identical"
    plan = flagged["writebackPlan"]
    assert plan["statusMessage"] == "XSTARS: Data check: 1 warning"
    assert not plan.get("tables") and not plan.get("images")
    assert run(CLEAN)["message"] == "Data check: no repeated groups or values found."


def test_ribbon_has_the_data_check_button():
    from pathlib import Path as P

    root = P(__file__).resolve().parents[1]
    assert 'id="run_data_check"' in (root / "ribbon/customUI14.xml").read_text("utf-8")
    import zipfile

    for name, part in (("XSTARS.xlam", "customUI/customUI.xml"),
                       ("XSTARS_mac.xlsm", "customUI/customUI14.xml")):
        with zipfile.ZipFile(root / "installer/mac/assets" / name) as archive:
            xml = archive.read(part).decode("utf-8")
            assert 'id="run_data_check"' in xml
            assert 'id="run_superplot"' in xml
            assert 'label="SuperPlot"' in xml
            more = xml.split('id="mnuMorePresets"', 1)[1]
            assert 'id="run_superplot"' not in more.split("</menu>", 1)[0]
    wps = (root / "wps-addon/ribbon.xml").read_text("utf-8")
    assert 'id="xstarsDataCheck"' in wps
    assert 'id="xstarsSuperPlot"' in wps
    presets = wps.split('id="xstarsPresetsGroup"', 1)[1].split("</group>", 1)[0]
    assert presets.index('id="xstarsELISA"') < presets.index('id="xstarsSuperPlot"')
    assert presets.index('id="xstarsSuperPlot"') < presets.index('id="xstarsMorePresetsMenu"')
    more = presets.split('id="xstarsMorePresetsMenu"', 1)[1]
    assert 'id="xstarsSuperPlot"' not in more
    assert (root / "wps-addon/assets/data-check.svg").exists()
    assert (root / "wps-addon/assets/superplot.svg").exists()
