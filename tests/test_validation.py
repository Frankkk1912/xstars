"""XSTARS agrees with R and GraphPad Prism on the validation data sets.

Reruns validation/stats/compare.py and compare_prism.py against the reference
output kept in git (r_ref.csv, prism/raw). Each script exits non-zero when any
check fails.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "validation" / "stats"


@pytest.mark.parametrize(
    ("script", "reference"),
    [("compare.py", "r_ref.csv"), ("compare_prism.py", "prism/raw")],
    ids=["R", "Prism"],
)
def test_matches_reference(script: str, reference: str, tmp_path: Path) -> None:
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, str(STATS / script), str(STATS / "data.csv"),
         str(STATS / reference), str(tmp_path / "comparison.csv")],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert " 0 failed" in result.stdout
