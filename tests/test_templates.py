"""The example workbook promises a test for each example; keep it true.

XSTARS_Templates.xlsx is built by scripts/build_templates.py. Each example
with ``expected`` names the test the statistics engine must report.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from xstars.config import DataType, PrismConfig, StatsMethod
from xstars.stats_engine import StatsEngine

ROOT = Path(__file__).resolve().parents[1]


BUILDER_PATH = ROOT / "scripts" / "build_templates.py"
if not BUILDER_PATH.exists():  # the sdist ships tests without scripts/
    pytest.skip("scripts/build_templates.py is not here", allow_module_level=True)


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_templates", BUILDER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


BUILDER = _load_builder()
CASES = [
    pytest.param(block, settings, method, id=f"{sheet.name}: {block.title} {settings}")
    for sheet in BUILDER.SHEETS
    for block in sheet.blocks
    for settings, method in block.expected
]
CONVERT = {"stats_method": StatsMethod, "data_type": DataType}


@pytest.mark.parametrize(("block", "settings", "method"), CASES)
def test_example_runs_the_promised_test(block, settings, method):
    config = PrismConfig()
    for name, value in settings.items():
        setattr(config, name, CONVERT[name](value) if name in CONVERT else value)
    frame = pd.DataFrame(block.rows, columns=block.header)
    assert StatsEngine(config).analyze(frame).method == method


def test_every_sheet_is_in_the_guide():
    assert [s.name for s in BUILDER.SHEETS] == list(BUILDER.SHEET_GUIDE)


def test_committed_workbook_matches_the_builder():
    openpyxl = pytest.importorskip("openpyxl")
    workbook = openpyxl.load_workbook(ROOT / "XSTARS_Templates.xlsx")
    assert workbook.sheetnames == ["Start Here", *(s.name for s in BUILDER.SHEETS)]
    for spec in BUILDER.SHEETS:
        sheet = workbook[spec.name]
        values = {c.value for row in sheet.iter_rows() for c in row if c.value is not None}
        for block in spec.blocks:
            assert block.title in values
            assert set(block.header) <= values


DATA_CHECK_CASES = [
    pytest.param(block, id=f"{sheet.name}: {block.title}")
    for sheet in BUILDER.SHEETS
    for block in sheet.blocks
    if block.findings is not None
]


@pytest.mark.parametrize("block", DATA_CHECK_CASES)
def test_data_check_example_finds_what_it_promises(block):
    from xstars.integrity import check_frame

    frame = pd.DataFrame(block.rows, columns=block.header)
    assert [f.kind for f in check_frame(frame)] == block.findings


def test_there_are_data_check_examples():
    assert DATA_CHECK_CASES
