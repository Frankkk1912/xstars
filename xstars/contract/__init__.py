"""Contract cases XSTARS and XLUMEN both check (see docs/contract/).

``fingerprint_cases.json``: tables, their canonical text and SHA-256 under
rule ``xstars-fp-1``. A program that computes fingerprints on its own (XLUMEN
does) passes when it gives the same text and hash for every case.

``analysis_cases.json``: fixed tables per preset and the numbers
``xstars.api.analyze`` must return for them.

Run ``python -m xstars.contract`` to check the installed XSTARS.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

CONTRACT_VERSION = "1"


def load_cases(name: str) -> dict[str, Any]:
    """``"fingerprint"`` or ``"analysis"``: the parsed case file."""
    text = resources.files(__name__).joinpath(f"{name}_cases.json").read_text(encoding="utf-8")
    return json.loads(text)


def case_table(case: dict[str, Any]) -> Any:
    """A fingerprint case's table as Python values (NaN and infinity restored)."""
    table = case["table"]
    if isinstance(table, str):
        return table

    def cell(value: Any) -> Any:
        if isinstance(value, dict) and set(value) == {"float"}:
            return float(value["float"])
        return value

    return [[cell(value) for value in row] for row in table]


def check_fingerprints(fingerprint: Any = None) -> list[str]:
    """Problems with *fingerprint* (a function: table -> hex), [] if none.

    *fingerprint* defaults to XSTARS's own. Tables given as text are passed
    as a string; others as a list of rows.
    """
    if fingerprint is None:
        from ..fingerprint import fingerprint as fingerprint
    problems = []
    for case in load_cases("fingerprint")["cases"]:
        got = fingerprint(case_table(case))
        if got != case["sha256"]:
            problems.append(f"fingerprint {case['name']}: got {got}, expected {case['sha256']}")
    return problems


def _close(got: Any, expected: Any, tolerance: dict[str, float]) -> bool:
    if expected is None or isinstance(expected, str):
        if expected is None and isinstance(got, float) and got != got:
            return True
        return got == expected or (expected is None and got is None)
    try:
        got = float(got)
    except (TypeError, ValueError):
        return False
    return abs(got - expected) <= max(tolerance["absolute"], tolerance["relative"] * abs(expected))


def check_analyses(analyze: Any = None) -> list[str]:
    """Problems with *analyze* (``xstars.api.analyze`` by default), [] if none."""
    if analyze is None:
        from ..api import analyze as analyze
    document = load_cases("analysis")
    problems: list[str] = []
    for case in document["cases"]:
        name = case["name"]
        # Fitted curves (ELISA) are solved iteratively: their numbers vary a
        # little across platforms, so such a case carries a looser tolerance.
        tolerance = case.get("tolerance", document["tolerance"])
        result = analyze(
            case["table"], case["preset"], plot=False,
            standards=case.get("standards"), **case["options"],
        )
        if result.fingerprint != case["fingerprint"]:
            problems.append(f"{name}: fingerprint {result.fingerprint} != {case['fingerprint']}")
        got_names = [analysis.name for analysis in result.analyses]
        want_names = [analysis["name"] for analysis in case["analyses"]]
        if got_names != want_names:
            problems.append(f"{name}: analyses {got_names} != {want_names}")
            continue
        for got, want in zip(result.analyses, case["analyses"]):
            label = f"{name}/{want['name'] or 'table'}"
            if got.stats.method != want["method"]:
                problems.append(f"{label}: method {got.stats.method!r} != {want['method']!r}")
            if not _close(got.stats.omnibus_p, want["omnibus_p"], tolerance):
                problems.append(f"{label}: omnibus p {got.stats.omnibus_p} != {want['omnibus_p']}")
            columns = [str(column) for column in got.data.columns]
            if columns != want["data"]["columns"]:
                problems.append(f"{label}: data columns {columns} != {want['data']['columns']}")
            rows = [list(row) for row in got.data.itertuples(index=False, name=None)]
            if len(rows) != len(want["data"]["rows"]):
                problems.append(f"{label}: {len(rows)} data rows != {len(want['data']['rows'])}")
            else:
                for i, (row, want_row) in enumerate(zip(rows, want["data"]["rows"])):
                    if len(row) != len(want_row) or not all(
                        _close(g, w, tolerance) for g, w in zip(row, want_row)
                    ):
                        problems.append(f"{label}: data row {i} {row} != {want_row}")
            pairs = got.stats.pairs
            if len(pairs) != len(want["pairs"]):
                problems.append(f"{label}: {len(pairs)} comparisons != {len(want['pairs'])}")
                continue
            for pair, want_pair in zip(pairs, want["pairs"]):
                where = f"{label}: {want_pair['a']} vs {want_pair['b']}"
                if (pair.group_a, pair.group_b, pair.test_name, pair.stars) != (
                    want_pair["a"], want_pair["b"], want_pair["test"], want_pair["stars"]
                ):
                    problems.append(f"{where}: {pair}")
                if not _close(pair.p_value, want_pair["p"], tolerance):
                    problems.append(f"{where}: p {pair.p_value} != {want_pair['p']}")
                if not _close(pair.statistic, want_pair["statistic"], tolerance):
                    problems.append(f"{where}: statistic {pair.statistic} != {want_pair['statistic']}")
    return problems
