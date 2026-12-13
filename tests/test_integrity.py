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
