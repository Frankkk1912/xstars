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

from xstars import api
from xstars.config import AnnotationFormat, DataType, PrismConfig, StatsMethod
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
CONVERT = {"stats_method": StatsMethod, "data_type": DataType,
           "annotation_format": AnnotationFormat}
# These read the first column as labels, or go through a preset
WHOLE_TABLE = {"grouped_chart"}


@pytest.mark.parametrize(("block", "settings", "method"), CASES)
def test_example_runs_the_promised_test(block, settings, method):
    if block.preset or WHOLE_TABLE & set(settings):
        result = api.analyze([block.header, *block.rows], block.preset, plot=False, **settings)
        assert [a.stats.method for a in result.analyses] == [method]
        return
    config = PrismConfig()
    for name, value in settings.items():
        setattr(config, name, CONVERT[name](value) if name in CONVERT else value)
    frame = pd.DataFrame(block.rows, columns=block.header)
    assert StatsEngine(config).analyze(frame).method == method


def _example(sheet: str, title: str):
    spec = next(s for s in BUILDER.SHEETS if s.name == sheet)
    return next(b for b in spec.blocks if b.title.startswith(title))


def _table(block):
    return [block.header, *block.rows]


def test_letters_example_has_the_letters_its_text_names():
    block = _example("Statistics", "Letters")
    result = api.analyze(_table(block), annotation_format="letters", plot=False)
    letters = dict(result.stats.summary)["Letters"]
    assert letters == "Control c; T1 b; T2 b; T3 a; T4 bc"


def test_kidney_is_the_tissue_without_a_difference():
    result = api.analyze(_table(_example("Grouped Chart", "Two columns")),
                         grouped_chart=True, plot=False)
    grouped = result.stats.grouped
    significant = {name: grouped.cluster(name).pairs[0].p_value < 0.05
                   for name in grouped.clusters}
    assert significant == {"Liver": True, "Kidney": False, "Heart": True}
    assert grouped.effects[-1].p < 0.05  # the interaction


def test_matched_experiments_find_what_independent_samples_miss():
    table = _table(_example("WB", "One experiment"))
    matched = api.analyze(table, "wb", preset_wb_matched=True, plot=False).stats
    plain = api.analyze(table, "wb", plot=False).stats
    assert all(pair.p_value < 0.05 for pair in matched.pairs)
    assert all(pair.p_value > 0.05 for pair in plain.pairs)


def test_wb_sheet_links_to_the_article():
    openpyxl = pytest.importorskip("openpyxl")
    spec = next(s for s in BUILDER.SHEETS if s.name == "WB")
    cell = openpyxl.load_workbook(ROOT / "XSTARS_Templates.xlsx")["WB"]["B3"]
    assert (cell.value, cell.hyperlink.target) == spec.link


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


def test_the_mutated_site_brings_the_luciferase_signal_back():
    stats = api.analyze(_table(_example("More Presets", "Dual luciferase")),
                        "luciferase", plot=False).stats
    significant = {pair.group_b: pair.p_value < 0.05 for pair in stats.pairs}
    assert significant == {"miR-mimic": True, "miR-mimic+Mut": False}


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
