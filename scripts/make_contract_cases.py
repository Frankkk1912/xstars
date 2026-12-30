"""Write xstars/contract/*_cases.json.

Fingerprint cases: the canonical text of each case is written here by hand,
so the file checks the rule, not just this implementation. Analysis cases:
expected numbers are what ``xstars.api.analyze`` returns now; regenerate only
when ANALYSIS_VERSION changes on purpose, and say so in the release notes.

    .venv/bin/python scripts/make_contract_cases.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from xstars import api  # noqa: E402
from xstars.config import ANALYSIS_VERSION  # noqa: E402
from xstars.contract import CONTRACT_VERSION  # noqa: E402
from xstars.fingerprint import RULE, canonical_text, fingerprint  # noqa: E402

OUT = ROOT / "xstars" / "contract"

# (name, what it shows, table, hand-written canonical text). A table is rows
# of JSON cells, or a string of tab-separated text.
FINGERPRINT_CASES: list[tuple[str, str, object, str]] = [
    (
        "xlumen_copy_full_precision",
        "What XLUMEN 0.5 copied: repr(float), 17 significant digits.",
        [["Control", "Drug A"], [12345.678901234567, 0.30000000000000004], [9876.54321, 1e-07]],
        "Control\tDrug A\n12345.6789\t0.3\n9876.54321\t1e-07\n",
    ),
    (
        "excel_read_15_digits",
        "The same table as Excel keeps it (15 digits): same fingerprint.",
        [["Control", "Drug A"], [12345.6789012346, 0.3], [9876.54321, 1e-07]],
        "Control\tDrug A\n12345.6789\t0.3\n9876.54321\t1e-07\n",
    ),
    (
        "tsv_text",
        "The same table as pasted text: same fingerprint.",
        "Control\tDrug A\r\n12345.678901234567\t0.30000000000000004\r\n9876.54321\t1e-07\r\n\r\n",
        "Control\tDrug A\n12345.6789\t0.3\n9876.54321\t1e-07\n",
    ),
    (
        "labeled_numeric_headers_as_text",
        "Labeled WB table; dose headers typed as text, numbers as integers.",
        [["Label", "0", "10", "100"], ["p-AKT", 1, 2, 3], ["GAPDH", 1, 2, 3]],
        "Label\t0\t10\t100\np-AKT\t1\t2\t3\nGAPDH\t1\t2\t3\n",
    ),
    (
        "labeled_numeric_headers_as_numbers",
        "The same table read from Excel: headers and values are floats.",
        [["Label", 0.0, 10.0, 100.0], ["p-AKT", 1.0, 2.0, 3.0], ["GAPDH", 1.0, 2.0, 3.0]],
        "Label\t0\t10\t100\np-AKT\t1\t2\t3\nGAPDH\t1\t2\t3\n",
    ),
    (
        "empty_cells_and_trailing_blanks",
        "Empty cells stay as empty fields; trailing empty rows and columns go.",
        [["A", "B", None], [1, None, None], [None, 2, ""], [None, None, None], ["", "  ", None]],
        "A\tB\n1\t\n\t2\n",
    ),
    (
        "text_cleanup",
        "Spaces around text, NFD accents, tabs and line breaks inside a cell.",
        [["  Ctrl ", "Café", "a\tb\nc"], [1, 2, 3]],
        "Ctrl\tCafé\ta b c\n1\t2\t3\n",
    ),
    (
        "number_forms",
        "Negative zero, large and small numbers, leading zeros, signs.",
        [["v"], [-0.0], [123456789012.0], [0.000012345678912], ["007"], ["+1.50"], [-2.5e-12], [1.00000000049]],
        "v\n0\n1.23456789e+11\n1.234567891e-05\n7\n1.5\n-2.5e-12\n1\n",
    ),
    (
        "missing_values",
        "NaN, infinities and pandas' missing-value text are empty cells.",
        [["A", "B"], [float("nan"), 1], ["nan", float("inf")], ["<NA>", 2]],
        "A\tB\n\t1\n\t\n\t2\n",
    ),
    (
        "booleans_and_text_numbers",
        "Booleans as Excel shows them; text that is not a plain number stays text.",
        [["flag", "note"], [True, "1,000"], [False, "5%"], [True, "1e3"]],
        "flag\tnote\nTRUE\t1,000\nFALSE\t5%\nTRUE\t1000\n",
    ),
]


def _json_table(table: object) -> object:
    """JSON has no NaN or infinity: write them as strings the reader turns back."""
    if isinstance(table, str):
        return table

    def cell(value: object) -> object:
        if isinstance(value, float) and not math.isfinite(value):
            return {"float": repr(value)}
        return value

    return [[cell(value) for value in row] for row in table]  # type: ignore[union-attr]


def fingerprint_cases() -> dict:
    cases = []
    for name, note, table, expected_text in FINGERPRINT_CASES:
        rows = table.splitlines() if isinstance(table, str) else table
        got = canonical_text([line.split("\t") for line in rows] if isinstance(table, str) else table)
        if got != expected_text:
            raise SystemExit(f"{name}: canonical text {got!r} != hand-written {expected_text!r}")
        sha = hashlib.sha256(expected_text.encode("utf-8")).hexdigest()
        if fingerprint(table) != sha:
            raise SystemExit(f"{name}: fingerprint() disagrees with the canonical text")
        cases.append({
            "name": name,
            "note": note,
            "table": _json_table(table),
            "canonical_text": expected_text,
            "sha256": sha,
        })
    return {
        "contract_version": CONTRACT_VERSION,
        "rule": RULE,
        "note": "Cells as JSON; {\"float\": \"nan\"} stands for a float NaN or infinity. "
                "A string table is tab-separated text.",
        "cases": cases,
    }


# name, preset, table, extra keyword options, standards (ELISA)
ANALYSIS_TABLES: list[tuple[str, str, list, dict, list | None]] = [
    (
        "generic_two_groups",
        "none",
        [["Control", "Treated"], [1.02, 1.85], [0.97, 2.10], [1.10, 1.93], [0.91, 2.24]],
        {},
        None,
    ),
    (
        "generic_three_groups",
        "none",
        [["Control", "Low", "High"], [10.1, 12.4, 15.8], [9.6, 13.0, 16.4], [10.4, 12.1, 17.1], [9.9, 12.8, 15.2]],
        {},
        None,
    ),
    (
        "wb_labeled",
        "wb",
        [
            ["Label", "Control", "siRNA-1", "siRNA-2"],
            ["p-AKT", 15230.5, 8120.25, 6050.75],
            ["p-AKT", 14810.0, 7905.5, 6312.0],
            ["p-AKT", 15502.25, 8344.0, 5899.5],
            ["GAPDH", 20110.0, 19876.5, 20345.25],
            ["GAPDH", 19850.75, 20012.0, 19788.5],
            ["GAPDH", 20290.5, 20150.25, 20033.0],
        ],
        {},
        None,
    ),
    (
        "qpcr_labeled_raw_ct",
        "qpcr",
        [
            ["Label", "Control", "Treated"],
            ["IL6", 27.81, 25.02],
            ["IL6", 27.95, 24.88],
            ["IL6", 27.66, 25.31],
            ["GAPDH", 17.12, 17.20],
            ["GAPDH", 17.30, 17.05],
            ["GAPDH", 17.01, 17.18],
        ],
        {},
        None,
    ),
    (
        "cck8_viability",
        "cck8",
        [
            ["Blank", "Control", "1", "10", "100"],
            [0.081, 1.452, 1.301, 0.902, 0.411],
            [0.079, 1.498, 1.276, 0.951, 0.388],
            [0.083, 1.420, 1.334, 0.877, 0.402],
        ],
        {},
        None,
    ),
    (
        "elisa_four_pl",
        "elisa",
        [["Control", "LPS"], [0.412, 1.105], [0.398, 1.188], [0.431, 1.062]],
        {"preset_elisa_fit_method": "four_pl"},
        [
            [0, 15.6, 31.25, 62.5, 125, 250, 500, 1000],
            [0.052, 0.118, 0.201, 0.355, 0.640, 1.050, 1.620, 2.110],
            [0.049, 0.124, 0.196, 0.362, 0.628, 1.071, 1.598, 2.135],
        ],
    ),
    # From analysis rules 1.8.
    (
        "generic_letters",
        "none",
        [
            ["Control", "Low", "Mid", "High"],
            [10.1, 10.9, 12.4, 15.8],
            [9.6, 10.2, 13.0, 16.4],
            [10.4, 11.3, 12.1, 17.1],
            [9.9, 10.6, 12.8, 15.2],
        ],
        {"annotation_format": "letters"},
        None,
    ),
    (
        "grouped_two_way",
        "none",
        [
            ["Time", "Control", "Drug A", "Drug B"],
            ["Day 1", 1.02, 1.35, 1.80],
            ["Day 1", 0.95, 1.42, 1.71],
            ["Day 1", 1.08, 1.28, 1.92],
            ["Day 3", 1.10, 1.95, 2.60],
            ["Day 3", 1.04, 2.08, 2.75],
            ["Day 3", 1.15, 1.88, 2.52],
            ["Day 7", 1.20, 2.40, 2.10],
            ["Day 7", 1.12, 2.55, 2.22],
            ["Day 7", 1.25, 2.31, 2.05],
        ],
        {"grouped_chart": True, "annotation_format": "letters", "cluster_letters": True},
        None,
    ),
    (
        "superplot_two_groups",
        "superplot",
        [
            ["Control", "Control", "Control", "Drug", "Drug", "Drug"],
            ["C1", "C2", "C3", "D1", "D2", "D3"],
            [12.1, 13.0, 11.4, 8.4, 8.8, 7.9],
            [11.8, 12.7, 11.6, 8.1, 8.5, 8.2],
        ],
        {},
        None,
    ),
]


# Closed-form statistics agree to ~1e-12 everywhere; fitted curves do not.
TOLERANCE = {"relative": 1e-9, "absolute": 1e-12}
FITTED_TOLERANCE = {"relative": 1e-6, "absolute": 1e-9}


def _number(value: object) -> object:
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return None
    return float(format(number, ".12g"))


def _frame(frame) -> dict:
    return {
        "columns": [str(column) for column in frame.columns],
        "rows": [[_number(value) for value in row] for row in frame.itertuples(index=False, name=None)],
    }


def _pairs(pairs) -> list[dict]:
    return [
        {
            "a": pair.group_a,
            "b": pair.group_b,
            "test": pair.test_name,
            "statistic": _number(pair.statistic),
            "p": _number(pair.p_value),
            "stars": pair.stars,
        }
        for pair in pairs
    ]


def _effect(effect) -> dict:
    return {
        "source": effect.source,
        "ss": _number(effect.ss),
        "df": _number(effect.df),
        "f": _number(effect.f),
        "p": _number(effect.p),
        "partial_eta2": _number(effect.partial_eta2),
    }


def _grouped(grouped) -> dict:
    """A grouped chart's analysis: the ANOVA table and each cluster's comparisons."""
    return {
        "mode": grouped.mode,
        "cluster_factor": grouped.cluster_factor,
        "series_factor": grouped.series_factor,
        "effects": [_effect(effect) for effect in grouped.effects],
        "residual": None if grouped.residual is None else _effect(grouped.residual),
        "within": [
            {"name": item.name, "pairs": _pairs(item.pairs), "letters": dict(item.letters)}
            for item in grouped.within
        ],
        "between": _pairs(grouped.between),
        "between_letters": dict(grouped.between_letters),
    }


def analysis_cases() -> dict:
    cases = []
    for name, preset, table, options, standards in ANALYSIS_TABLES:
        result = api.analyze(table, preset, plot=False, standards=standards, **options)
        analyses = []
        for analysis in result.analyses:
            stats = analysis.stats
            entry = {
                "name": analysis.name,
                "data": _frame(analysis.data),
                "method": stats.method,
                "selection": stats.selection,
                "omnibus_p": _number(stats.omnibus_p),
                "pairs": _pairs(stats.pairs),
            }
            # Only on analyses that have them (from analysis rules 1.8).
            if stats.letters:
                entry["letters"] = dict(stats.letters)
            if stats.grouped is not None:
                entry["grouped"] = _grouped(stats.grouped)
            analyses.append(entry)
        case = {
            "name": name,
            "preset": preset,
            "table": table,
            "options": options,
            "fingerprint": result.fingerprint,
            "labeled": result.labeled,
            "analyses": analyses,
        }
        if standards is not None:
            case["standards"] = standards
        if preset == "elisa":
            # Concentrations come from an iterative curve fit: about 1e-9
            # relative differences between platforms are expected.
            case["tolerance"] = FITTED_TOLERANCE
        cases.append(case)
    return {
        "contract_version": CONTRACT_VERSION,
        "analysis_version": ANALYSIS_VERSION,
        "tolerance": TOLERANCE,
        "note": "Numbers are rounded to 12 significant digits; compare within the tolerance "
                "(a case's own tolerance, if it has one, replaces this one).",
        "cases": cases,
    }


def main() -> None:
    for name, document in (("fingerprint", fingerprint_cases()), ("analysis", analysis_cases())):
        path = OUT / f"{name}_cases.json"
        path.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
