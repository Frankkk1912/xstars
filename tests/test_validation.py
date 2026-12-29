"""XSTARS agrees with R and GraphPad Prism on the validation data sets.

Reruns validation/stats/compare.py and compare_prism.py,
validation/curves/compare_prism.py, validation/letters/compare.py and
validation/twoway/compare.py and validation/wbratio/compare.py and
compare_prism.py against
the reference output kept in git (r_ref.csv, prism/raw). Each script exits
non-zero when any check fails.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "validation" / "stats"
CURVES = ROOT / "validation" / "curves"
LETTERS = ROOT / "validation" / "letters"
TWOWAY = ROOT / "validation" / "twoway"
WBRATIO = ROOT / "validation" / "wbratio"
SURVIVAL = ROOT / "validation" / "survival"
SIMULATIONS = ROOT / "validation" / "simulations"


def _run(args: list[str]) -> subprocess.CompletedProcess:
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


@pytest.mark.parametrize(
    ("script", "reference"),
    [("compare.py", "r_ref.csv"), ("compare_prism.py", "prism/raw")],
    ids=["R", "Prism"],
)
def test_matches_reference(script: str, reference: str, tmp_path: Path) -> None:
    result = _run([str(STATS / script), str(STATS / "data.csv"),
                   str(STATS / reference), str(tmp_path / "comparison.csv")])
    assert result.returncode == 0, result.stdout + result.stderr
    assert " 0 failed" in result.stdout


def test_curve_fits_match_prism(tmp_path: Path) -> None:
    result = _run([str(CURVES / "compare_prism.py"), str(CURVES),
                   str(CURVES / "prism" / "raw"), str(tmp_path / "comparison.csv")])
    assert result.returncode == 0, result.stdout + result.stderr
    assert " 0 failed" in result.stdout


def test_letters_match_multcompview() -> None:
    result = _run([str(LETTERS / "compare.py"), str(LETTERS / "patterns.csv"),
                   str(LETTERS / "r_ref.csv")])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "312 patterns checked" in result.stdout
    assert " 0 failed" in result.stdout


def test_two_way_anova_matches_r(tmp_path: Path) -> None:
    result = _run([str(TWOWAY / "compare.py"), str(TWOWAY / "data.csv"),
                   str(TWOWAY / "r_ref.csv"), str(tmp_path / "comparison.csv")])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "765 results compared, 0 failed" in result.stdout


def test_two_way_anova_matches_prism(tmp_path: Path) -> None:
    result = _run([str(TWOWAY / "compare_prism.py"), str(TWOWAY / "data.csv"),
                   str(TWOWAY / "prism" / "raw"), str(tmp_path / "comparison.csv")])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "624 results compared, 0 failed" in result.stdout


def test_wb_ratio_tests_match_r(tmp_path: Path) -> None:
    result = _run([str(WBRATIO / "compare.py"), str(WBRATIO / "data.csv"),
                   str(WBRATIO / "r_ref.csv"), str(tmp_path / "comparison.csv")])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "82/82 agree" in result.stdout


def test_wb_ratio_tests_match_prism(tmp_path: Path) -> None:
    result = _run([str(WBRATIO / "compare_prism.py"), str(WBRATIO / "data.csv"),
                   str(WBRATIO / "prism" / "raw"), str(tmp_path / "comparison.csv")])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "98 results compared, 0 failed" in result.stdout


def test_survival_matches_r(tmp_path: Path) -> None:
    result = _run([str(SURVIVAL / "compare.py"), str(SURVIVAL / "data.csv"),
                   str(SURVIVAL / "r_ref.csv"), str(tmp_path / "comparison.csv")])
    assert result.returncode == 0, result.stdout + result.stderr
    assert " 0 failed" in result.stdout


def test_simulation_rules_decide_as_the_engine_does() -> None:
    result = _run([str(SIMULATIONS / "check.py"), "5"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert ", 0 failed" in result.stdout


def test_simulated_rates_in_the_docs_can_be_rerun(tmp_path: Path) -> None:
    """A tenth of the tables gives the committed rates within chance."""
    result = _run([str(SIMULATIONS / "released.py"), str(tmp_path / "released.csv"), "20000"])
    assert result.returncode == 0, result.stdout + result.stderr
    kept, again = (pd.read_csv(p) for p in (SIMULATIONS / "released.csv", tmp_path / "released.csv"))
    assert kept.setting.tolist() == again.setting.tolist()
    assert ((kept.rerun_percent - again.rerun_percent).abs() < 5 * again.standard_error + 0.05).all()


def test_simulated_spread_note_is_the_one_xstars_gives(tmp_path: Path) -> None:
    result = _run([str(SIMULATIONS / "spread_note.py"), str(tmp_path / "spread_note.csv"), "2000"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "notes compared with XSTARS, all the same" in result.stdout
