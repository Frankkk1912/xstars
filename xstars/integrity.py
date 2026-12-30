"""Data check: groups that may be the same numbers entered twice.

A block of values pasted into the wrong column, or one group typed in again
with a constant added, gives a clean-looking figure that is wrong. This
module looks at the table before any statistics and lists what is worth a
second look. It never changes a value, a test or a P value.

For each pair of groups (columns of the wide table):

- ``identical``: the same values in the same rows.
- ``reordered``: the same values in another order.
- ``offset``: one group is the other plus a constant.
- ``scaled``: one group is the other times a constant (also when the
  product was rounded to the decimals shown).
- ``shared``: at least ``MIN_SHARED`` values are the same in the same rows,
  or at least half of the smaller group (and ``MIN_SHARED`` values) occurs in
  both, in any rows.

And within the table:

- ``same rows``: two rows (replicates) with the same values in every group.
- ``repeated``: one value occurs ``MIN_REPEATS`` times or more in a group.

Chance decides how much a match means. Scores and other coarse data repeat
values all the time, so the table is first sized up in *levels*: how many
steps of its last decimal place its range spans. Whole-group matches (the
first four) count when the table has at least ``COLUMN_LEVELS`` levels and
the match is long enough to be unlikely (levels ** values >= ``COLUMN_ODDS``);
below that, identical groups are still listed, as a note. Matches of single
values (the last three) need ``FINE_LEVELS`` levels. Constant groups, such as
a control normalised to 1, are left out.

A finding is a prompt to compare the table with the lab record. It is not a
verdict: matches do happen by chance, more often with few decimals.

The check runs only when asked: the Data Check button (Tools) in Excel and
WPS, or ``xstars.api.data_check``. An analysis does not run it.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

RULE = "xstars-check-1"  # bump when a rule or a threshold changes

IDENTICAL, REORDERED, OFFSET, SCALED, SHARED, SAME_ROWS, REPEATED = (
    "identical", "reordered", "offset", "scaled", "shared", "same rows", "repeated")
WARNING, NOTE = "warning", "note"

MIN_VALUES = 3  # a pair of groups needs this many values in common rows
MIN_SHARED = 3
MIN_REPEATS = 3
FINE_LEVELS = 100
COLUMN_LEVELS = 25
SURE_LEVELS = 1000  # values shared in different rows are a warning from here
COLUMN_ODDS = 1e4
MAX_DECIMALS = 6  # more decimals than this means computed, unrounded values
REL_TOL = 1e-9


@dataclass(frozen=True)
class Finding:
    kind: str
    level: str  # "warning" or "note"
    groups: tuple[str, ...]
    text: str
    rows: tuple[int, ...] = ()  # 1-based data rows the finding points at


def check_groups(groups: Mapping[str, Sequence[Any]]) -> list[Finding]:
    """Findings for *groups* (name → values, row by row; blanks as None/NaN)."""
    names = [str(name) for name in groups]
    columns = [_numbers(values) for values in groups.values()]
    height = max((c.size for c in columns), default=0)
    columns = [np.concatenate([c, np.full(height - c.size, np.nan)]) for c in columns]
    values = np.concatenate(columns) if columns else np.array([])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return []
    decimals = max(_decimals(v) for v in values)
    span = float(values.max() - values.min())
    levels = span * 10 ** decimals + 1
    fine = levels >= FINE_LEVELS

    findings: list[Finding] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            found = _pair(names[i], columns[i], names[j], columns[j], levels)
            if found:
                findings.append(found)
    if fine:
        findings.extend(_same_rows(names, columns))
        for name, column in zip(names, columns):
            findings.extend(_repeats(name, column))
    findings.sort(key=lambda f: f.level != WARNING)
    return findings


def check_frame(frame: Any) -> list[Finding]:
    """Findings for a wide table (columns = groups, rows = replicates)."""
    import pandas as pd

    groups = {}
    seen: dict[str, int] = {}
    for index in range(frame.shape[1]):
        name = str(frame.columns[index])
        seen[name] = seen.get(name, 0) + 1
        label = name if seen[name] == 1 and list(frame.columns).count(name) == 1 else f"{name} ({seen[name]})"
        groups[label] = pd.to_numeric(frame.iloc[:, index], errors="coerce").to_numpy(dtype=float)
    return check_groups(groups)


def counts(findings: Sequence[Finding]) -> tuple[int, int]:
    """(warnings, notes)."""
    warnings = sum(f.level == WARNING for f in findings)
    return warnings, len(findings) - warnings


def summary(findings: Sequence[Finding]) -> str:
    """For example "Data check: 1 warning, 2 notes"."""
    if not findings:
        return "Data check: no repeated groups or values found"
    return "Data check: " + ", ".join(
        f"{n} {word}{'s' if n != 1 else ''}"
        for n, word in zip(counts(findings), ("warning", "note")) if n)


def report(findings: Sequence[Finding]) -> str:
    """What the Data Check tool shows: the summary, the findings, what to do."""
    if not findings:
        return summary(findings) + "."
    lines = [f"{'!' if f.level == WARNING else '·'} {f.text}" for f in findings]
    return "\n".join([summary(findings), "", *lines, "",
                      "Compare these with your records. Nothing was changed."])


# --- pairs of groups -------------------------------------------------------

def _pair(name_a: str, a: np.ndarray, name_b: str, b: np.ndarray, levels: float) -> Finding | None:
    both = np.isfinite(a) & np.isfinite(b)
    rows = tuple(int(r) + 1 for r in np.flatnonzero(both))
    x, y = a[both], b[both]
    all_a, all_b = a[np.isfinite(a)], b[np.isfinite(b)]
    if x.size < MIN_VALUES or _constant(all_a) or _constant(all_b):
        return None
    pair = (name_a, name_b)
    aligned = x.size == all_a.size == all_b.size
    whole = levels >= COLUMN_LEVELS and levels ** x.size >= COLUMN_ODDS
    if aligned and all(_eq(p, q) for p, q in zip(x, y)):
        level = WARNING if whole else NOTE
        return Finding(IDENTICAL, level, pair,
                       f"{name_a} and {name_b} hold the same {x.size} values in the same rows.", rows)
    if not whole:
        return None
    if all_a.size == all_b.size and all(_eq(p, q) for p, q in zip(np.sort(all_a), np.sort(all_b))):
        return Finding(REORDERED, WARNING, pair,
                       f"{name_a} and {name_b} hold the same {all_a.size} values in a different order.")
    if aligned:
        shift = float(np.median(y - x))
        if all(_eq(q, p + shift) for p, q in zip(x, y)):
            sign = "+" if shift > 0 else "−"
            return Finding(OFFSET, WARNING, pair,
                           f"{name_b} = {name_a} {sign} {_fmt(abs(shift))} in every row.", rows)
        for (n1, v1), (n2, v2) in (((name_a, x), (name_b, y)), ((name_b, y), (name_a, x))):
            factor, rounded = _factor(v1, v2)
            if factor is not None:
                tail = " (after rounding)" if rounded else ""
                return Finding(SCALED, WARNING, pair,
                               f"{n2} = {n1} × {_fmt(factor)} in every row{tail}.", rows)
    if levels < FINE_LEVELS:
        return None
    same = tuple(r for r, p, q in zip(rows, x, y) if _eq(p, q))
    if len(same) >= MIN_SHARED:
        return Finding(SHARED, WARNING, pair,
                       f"{name_a} and {name_b} hold the same value in data rows {_list(same)}.", same)
    shared = sum((Counter(_keys(all_a)) & Counter(_keys(all_b))).values())
    smaller = min(all_a.size, all_b.size)
    if shared >= max(MIN_SHARED, math.ceil(smaller / 2)):
        level = WARNING if levels >= SURE_LEVELS else NOTE
        return Finding(SHARED, level, pair,
                       f"{name_a} and {name_b} share {shared} of {smaller} values.")
    return None


def _factor(x: np.ndarray, y: np.ndarray) -> tuple[float | None, bool]:
    """k when y = k·x in every row: (k, False) exactly, (k, True) after rounding y."""
    if np.any(x == 0):
        return None, False
    k = float(y[np.argmax(np.abs(x))] / x[np.argmax(np.abs(x))])
    if not _eq(k, 1.0) and all(_eq(q, k * p) for p, q in zip(x, y)):
        return k, False
    places = max(_decimals(v) for v in y)
    if places > MAX_DECIMALS:
        return None, False
    tol = 0.5 * 10.0 ** -places * (1 + 1e-6)
    if np.any(np.abs(y) < 100 * tol):  # too few digits left to tell
        return None, False
    low, high = -math.inf, math.inf
    for p, q in zip(x, y):
        ends = sorted(((q - tol) / p, (q + tol) / p))
        low, high = max(low, ends[0]), min(high, ends[1])
    if low > high or low <= 1.0 <= high:
        return None, False
    return (low + high) / 2, True


# --- within the table ------------------------------------------------------

def _same_rows(names: list[str], columns: list[np.ndarray]) -> list[Finding]:
    keep = [i for i, c in enumerate(columns) if not _constant(c[np.isfinite(c)])]
    if len(keep) < 3:
        return []
    table = np.column_stack([columns[i] for i in keep])
    seen: dict[tuple[str, ...], int] = {}
    findings = []
    for r, row in enumerate(table):
        if not np.all(np.isfinite(row)):
            continue
        key = tuple(_keys(row))
        if key in seen:
            findings.append(Finding(
                SAME_ROWS, WARNING, tuple(names[i] for i in keep),
                f"Data rows {seen[key] + 1} and {r + 1} hold the same values in all {len(keep)} groups.",
                (seen[key] + 1, r + 1)))
        else:
            seen[key] = r
    return findings


def _repeats(name: str, column: np.ndarray) -> list[Finding]:
    values = column[np.isfinite(column)]
    if _constant(values):
        return []
    return [Finding(REPEATED, NOTE, (name,),
                    f"{name}: the value {_fmt(float(key))} occurs {count} times.",
                    tuple(int(r) + 1 for r in np.flatnonzero(np.isfinite(column))
                          if _key(column[r]) == key))
            for key, count in Counter(_keys(values)).items() if count >= MIN_REPEATS]


# --- numbers ---------------------------------------------------------------

def _numbers(values: Sequence[Any]) -> np.ndarray:
    out = []
    for v in values:
        try:
            out.append(float(v) if v is not None and v != "" else math.nan)
        except (TypeError, ValueError):
            out.append(math.nan)
    return np.array(out, dtype=float)


def _eq(p: float, q: float) -> bool:
    return abs(p - q) <= REL_TOL * max(abs(p), abs(q))


def _constant(values: np.ndarray) -> bool:
    return values.size == 0 or all(_eq(v, values[0]) for v in values)


def _key(value: float) -> str:
    return f"{value:.10g}"  # the precision the data fingerprint uses


def _keys(values: np.ndarray) -> list[str]:
    return [_key(float(v)) for v in values]


def _decimals(value: float) -> int:
    """Decimal places needed to write *value* (at most 10)."""
    for places in range(11):
        scaled = abs(value) * 10 ** places
        if abs(scaled - round(scaled)) <= 1e-9 * max(1.0, scaled):
            return places
    return 10


def _list(rows: Sequence[int]) -> str:
    return ", ".join(str(r) for r in rows)


def _fmt(value: float) -> str:
    return f"{value:.4g}"
