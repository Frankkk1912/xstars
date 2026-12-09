"""The data fingerprint XSTARS and XLUMEN share (rule ``xstars-fp-1``).

A fingerprint names the table a figure was made from. XLUMEN computes it
when it copies a table for XSTARS; XSTARS computes it from the selection it
analyzes and writes it into the figure files it saves. The two match only if
both sides turn the table into the same text, so the rule is written down in
``docs/contract/data-fingerprint.md`` and pinned by the cases in
``xstars/contract/fingerprint_cases.json``.

The rule in short: every cell becomes canonical text (numbers rounded to 10
significant digits, ``%.10g``), cells are joined with tabs and rows with
newlines, and the UTF-8 bytes are hashed with SHA-256.

This module is plain Python (no numpy or pandas needed) so XLUMEN can copy
it as it is. Change it only together with a new rule id.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Iterable
from datetime import date, datetime, time
from typing import Any

RULE = "xstars-fp-1"
METADATA_KEY = "xstars-data-sha256"
SIGNIFICANT_DIGITS = 10

# A cell typed as text that is really a number, as Excel would read it.
_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_WHITESPACE_RE = re.compile(r"[\t\r\n]+")


def format_number(value: float) -> str:
    """A finite number as text with 10 significant digits (C ``%.10g``)."""
    text = format(float(value), f".{SIGNIFICANT_DIGITS}g")
    return "0" if text == "-0" else text


def canonical_cell(value: Any) -> str:
    """The text one cell contributes to the fingerprint.

    - Empty: ``None``, NaN, infinities and blank text give ``""``.
    - Numbers (and text that is a plain decimal number, such as a header
      ``"10"``) give ``format_number``: ``1.0`` and ``"1"`` are both ``"1"``.
    - ``True``/``False`` give ``"TRUE"``/``"FALSE"``, as Excel shows them.
    - Dates give ISO 8601 text.
    - Other text is NFC-normalized, tabs and line breaks become one space,
      and leading and trailing spaces are dropped.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    item = getattr(value, "item", None)  # numpy scalars
    if callable(item) and not isinstance(value, (str, bytes)):
        try:
            value = item()
        except (TypeError, ValueError):
            pass
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        number = float(value)
        return format_number(number) if math.isfinite(number) else ""
    if isinstance(value, (datetime, date, time)):
        text = value.isoformat()
        return "" if text == "NaT" else text
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    text = unicodedata.normalize("NFC", str(value))
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if text.lower() in ("nan", "nat", "<na>"):
        # Missing values as pandas writes them; never real lab labels.
        return ""
    if _NUMBER_RE.fullmatch(text):
        number = float(text)
        return format_number(number) if math.isfinite(number) else ""
    return text


def canonical_rows(rows: Iterable[Iterable[Any]]) -> list[list[str]]:
    """Canonical cells, padded to one width, trailing empty rows and columns cut."""
    if isinstance(rows, (str, bytes)) or hasattr(rows, "columns"):
        raise TypeError("Pass rows of cells; use fingerprint() for text or a DataFrame.")
    table = [[canonical_cell(cell) for cell in row] for row in rows]
    width = max((len(row) for row in table), default=0)
    table = [row + [""] * (width - len(row)) for row in table]
    while table and not any(table[-1]):
        table.pop()
    while width and not any(row[width - 1] for row in table):
        width -= 1
    return [row[:width] for row in table]


def canonical_text(rows: Iterable[Iterable[Any]]) -> str:
    """The exact text that is hashed: tab-separated cells, ``\\n`` after each row."""
    return "".join("\t".join(row) + "\n" for row in canonical_rows(rows))


def data_fingerprint(rows: Iterable[Iterable[Any]]) -> str:
    """SHA-256 (lowercase hex) of ``canonical_text(rows)``.

    *rows* is the table as selected or copied, header row first, one list of
    cells per row. A table with no non-empty cell has no fingerprint and
    raises ``ValueError``.
    """
    text = canonical_text(rows)
    if not text:
        raise ValueError("An empty table has no data fingerprint.")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def frame_rows(frame: Any) -> list[list[Any]]:
    """A pandas DataFrame as rows: the column names, then the values.

    The index is left out, as it is not part of a selection.
    """
    return [list(frame.columns)] + [list(row) for row in frame.itertuples(index=False, name=None)]


def table_rows(table: Any) -> list[list[Any]]:
    """Rows from a DataFrame, a TSV string, or a list of rows."""
    if hasattr(table, "columns") and hasattr(table, "itertuples"):
        return frame_rows(table)
    if isinstance(table, str):
        lines = table.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        return [line.split("\t") for line in lines]
    return [list(row) for row in table]


def fingerprint(table: Any) -> str:
    """Fingerprint of a DataFrame, TSV text, or rows (see ``data_fingerprint``)."""
    return data_fingerprint(table_rows(table))
