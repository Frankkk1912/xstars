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
    assert summary(found) == "1 warning"
    assert summary([]) == "No repeated groups or values found"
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


# --- in the analysis -------------------------------------------------------

PASTED = [["Control", "Drug L", "Drug H"],
          [0.452, 0.612, 0.612], [0.431, 0.588, 0.588], [0.467, 0.634, 0.634], [0.449, 0.601, 0.601]]
CLEAN = [row[:2] + [v] for row, v in zip(PASTED, ["Drug H", 0.812, 0.790, 0.835, 0.774])]


def _plan_rows(table):
    from xstars.application.analysis import analyze_selection
    from xstars.application.contracts import SelectionPayload
    from xstars.config import PrismConfig

    result = analyze_selection(
        SelectionPayload(sheet="Sheet1", address="A1:C5", values=table),
        PrismConfig(), output_start_cell="A8")
    rows = [row for table in result.writeback_plan.tables for row in table.values]
    return result, rows


def test_result_sheet_gets_a_data_check_row():
    result, rows = _plan_rows(PASTED)
    start = rows.index(["Data check", "1 warning"])
    assert rows[start + 1] == ["", "Drug L and Drug H hold the same 4 values in the same rows."]
    assert result.writeback_plan.status_message.endswith("| Data check: 1 warning")
    clean, rows = _plan_rows(CLEAN)
    assert ["Data check", "No repeated groups or values found"] in rows
    assert "Data check" not in clean.writeback_plan.status_message


def test_the_check_changes_no_number():
    from xstars import api

    flagged, clean_frame = api.analyze(PASTED, plot=False), pd.DataFrame(PASTED[1:], columns=PASTED[0])
    assert [f.kind for f in flagged.data_check] == ["identical"]
    from xstars.config import PrismConfig
    from xstars.stats_engine import StatsEngine

    direct = StatsEngine(PrismConfig()).analyze(clean_frame)
    assert [p.p_value for p in flagged.stats.pairs] == [p.p_value for p in direct.pairs]


def test_api_provenance_and_labeled_tables():
    from xstars import api
    from xstars.contract import load_cases

    result = api.analyze(PASTED, plot=False)
    assert result.analyses[0].provenance["data_check"] == {
        "rule": "xstars-check-1", "warnings": 1, "notes": 0}
    wb = api.analyze(load_cases("analysis")["cases"][2]["table"], "wb", plot=False)
    assert wb.labeled and wb.data_check == []
    assert wb.analyses[0].provenance["data_check"]["warnings"] == 0


def test_data_check_is_never_saved_as_a_setting(tmp_path):
    from xstars.config import PrismConfig

    path = tmp_path / "settings.json"
    PrismConfig(data_check="1,0").save(path)
    assert "data_check" not in json.loads(path.read_text(encoding="utf-8"))
    assert PrismConfig.load(path).data_check == ""


def test_hint_for_the_settings_window():
    from xstars.integrity import hint

    assert hint([]) == ""
    assert hint(check_groups({"A": [1.23, 1.41, 1.08], "B": [1.73, 1.91, 1.58]})) == (
        "Data check: B = A + 0.5 in every row. Compare with your records.")
