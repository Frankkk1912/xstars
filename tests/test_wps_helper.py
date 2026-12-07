"""The WPS installer helper refreshes WPS's cached copy of the add-in."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HELPER = Path(__file__).resolve().parents[1] / "installer" / "wps" / "wps_helper.py"


@pytest.fixture
def helper():
    if not HELPER.is_file():
        pytest.skip("installer/ is not in the source distribution")
    spec = importlib.util.spec_from_file_location("wps_helper", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clear_cached_addin_removes_only_xstars_copies(helper, tmp_path):
    for name in ("xstars-wps-addon_1.6.0", "xstars-wps-addon_1.5.1", "other-addon_1.0"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "main.js").write_text("old", encoding="utf-8")
    (tmp_path / "publish.xml").write_text("<jsplugins/>", encoding="utf-8")

    removed = helper.clear_cached_addin(tmp_path)

    assert sorted(p.name for p in removed) == ["xstars-wps-addon_1.5.1", "xstars-wps-addon_1.6.0"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other-addon_1.0", "publish.xml"]


def test_clear_cached_addin_without_jsaddons(helper, tmp_path):
    assert helper.clear_cached_addin(tmp_path / "missing") == []
