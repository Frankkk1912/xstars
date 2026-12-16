"""From a saved figure back to the workbook it was made from.

Every figure XSTARS saves carries the fingerprint of the table it was drawn
from (``xstars.fingerprint``) and a provenance record (``xstars.provenance``).
This module reads them back and checks them against a workbook file:

- ``read_figure`` reads the fingerprint and the record from a PNG, SVG, PDF,
  TIFF or JPEG file.
- ``verify_figure`` reads a workbook's cells straight from the ``.xlsx`` file
  (Excel is not needed), recomputes fingerprints and says which sheet and
  range the figure's data is in.
- ``find_source`` does that for every workbook in a folder.

A match means the cells hold the same table the figure was drawn from. It is
a way to find and re-check the data, not proof against tampering: the record
inside a figure file can be edited like any other metadata, and it is lost
when a figure is re-saved by another program or pasted as a screenshot.

Workbooks are read with the standard library only (``zipfile`` and
``xml.etree``): the values Excel or WPS saved, including the last result of
each formula. Format: ``docs/contract/verify.md``.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from .fingerprint import METADATA_KEY, RULE, canonical_cell
from .provenance import PROVENANCE_KEY, parse_metadata_text

FIGURE_SUFFIXES = (".png", ".svg", ".pdf", ".tif", ".tiff", ".jpg", ".jpeg")
WORKBOOK_SUFFIXES = (".xlsx", ".xlsm", ".csv", ".tsv")

MATCH = "match"
CHANGED = "changed"
NO_MATCH = "no_match"
NO_FINGERPRINT = "no_fingerprint"
UNSUPPORTED_RULE = "unsupported_rule"

# A sheet whose used area is larger than this is only checked at the range
# the figure names (or the caller gives); trying every rectangle would not end.
_MAX_SEARCH_CELLS = 400_000
_FINGERPRINT_RE = re.compile(rf"{METADATA_KEY}\s*[:=]\s*([0-9a-fA-F]{{64}})")
_PROVENANCE_RE = re.compile(rf"{PROVENANCE_KEY}\s*:\s*(\{{.*\}})")


class VerifyError(ValueError):
    """A figure or workbook file could not be read."""


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FigureInfo:
    """What a figure file says about the data it was drawn from."""

    path: str
    fingerprint: str = ""  # 64 hex digits, or "" when the file carries none
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def rule(self) -> str:
        """The fingerprint rule; figures from 1.7 all use ``xstars-fp-1``."""
        return str(self.provenance.get("fingerprint_rule") or (RULE if self.fingerprint else ""))

    @property
    def source_workbook(self) -> str:
        return str(self.provenance.get("source_workbook") or "")

    @property
    def source_sheet(self) -> str:
        return str(self.provenance.get("source_sheet") or "")

    @property
    def source_range(self) -> str:
        return str(self.provenance.get("source_range") or "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "fingerprint": self.fingerprint,
            "rule": self.rule,
            "provenance": dict(self.provenance),
        }


def _png_texts(data: bytes) -> list[str]:
    texts: list[str] = []
    position = 8
    while position + 8 <= len(data):
        length = int.from_bytes(data[position:position + 4], "big")
        kind = data[position + 4:position + 8]
        body = data[position + 8:position + 8 + length]
        position += 12 + length
        try:
            if kind == b"tEXt":
                key, _, value = body.partition(b"\x00")
                texts.append(f"{key.decode('latin-1')}: {value.decode('latin-1')}")
            elif kind == b"zTXt":
                key, _, rest = body.partition(b"\x00")
                texts.append(f"{key.decode('latin-1')}: {zlib.decompress(rest[1:]).decode('latin-1')}")
            elif kind == b"iTXt":
                key, _, rest = body.partition(b"\x00")
                compressed = rest[0:1] == b"\x01"
                _language, _, rest = rest[2:].partition(b"\x00")
                _translated, _, value = rest.partition(b"\x00")
                if compressed:
                    value = zlib.decompress(value)
                texts.append(f"{key.decode('latin-1')}: {value.decode('utf-8', 'replace')}")
        except (zlib.error, IndexError):
            continue
        if kind == b"IEND":
            break
    return texts


def _pdf_string(raw: bytes) -> str:
    """The text of a PDF literal string body (escapes and UTF-16 undone)."""
    out = bytearray()
    index = 0
    simple = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}
    while index < len(raw):
        char = raw[index:index + 1]
        if char != b"\\":
            out += char
            index += 1
            continue
        nxt = raw[index + 1:index + 2]
        if nxt in simple:
            out += simple[nxt]
            index += 2
        elif nxt.isdigit():
            digits = re.match(rb"[0-7]{1,3}", raw[index + 1:index + 4])
            code = digits.group(0) if digits else b"0"
            out.append(int(code, 8) & 0xFF)
            index += 1 + len(code)
        elif nxt in (b"\n", b"\r"):
            index += 2
        else:
            out += nxt
            index += 2
    data = bytes(out)
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16-be", "replace")
    return data.decode("latin-1")


def _pdf_texts(data: bytes) -> list[str]:
    texts: list[str] = []
    for match in re.finditer(rb"/(?:Subject|Keywords)\s*", data):
        start = match.end()
        if data[start:start + 1] == b"(":
            depth, index = 1, start + 1
            while index < len(data) and depth:
                char = data[index:index + 1]
                if char == b"\\":
                    index += 1
                elif char == b"(":
                    depth += 1
                elif char == b")":
                    depth -= 1
                index += 1
            texts.append(_pdf_string(data[start + 1:index - 1]))
        elif data[start:start + 1] == b"<":
            end = data.find(b">", start)
            try:
                raw = bytes.fromhex(data[start + 1:end].decode("ascii"))
            except ValueError:
                continue
            texts.append(_pdf_string(raw.replace(b"\\", b"\\\\")))
    return texts


def _pillow_texts(data: bytes) -> list[str]:
    try:
        from PIL import Image
    except ImportError as exc:  # Pillow is a core dependency; be clear if it is gone
        raise VerifyError("Reading TIFF and JPEG figures needs Pillow.") from exc
    texts: list[str] = []
    try:
        with Image.open(io.BytesIO(data)) as image:
            texts += [str(value) for value in image.info.values() if isinstance(value, str)]
            tags = getattr(image, "tag_v2", None)
            if tags is not None and 270 in tags:
                texts.append(str(tags[270]))
            exif = image.getexif()
            if 270 in exif:
                texts.append(str(exif[270]))
    except Exception as exc:  # noqa: BLE001 - Pillow raises many kinds of errors
        raise VerifyError(f"Not a readable image: {exc}") from exc
    return texts


def _figure_texts(data: bytes, suffix: str) -> list[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return _png_texts(data)
    if data.startswith(b"%PDF"):
        return _pdf_texts(data)
    if suffix == ".svg" or data.lstrip()[:5] in (b"<?xml", b"<svg "):
        return [html.unescape(data.decode("utf-8", "replace"))]
    return _pillow_texts(data)


def _read_figure_bytes(data: bytes, name: str) -> FigureInfo:
    fingerprint = ""
    provenance: dict[str, Any] = {}
    for text in _figure_texts(data, Path(name).suffix.lower()):
        parsed = parse_metadata_text(text)
        if not provenance:
            record = parsed.get("provenance")
            if not isinstance(record, dict):
                found = _PROVENANCE_RE.search(text)
                if found:
                    try:
                        record = json.loads(found.group(1))
                    except ValueError:
                        record = None
            if isinstance(record, dict):
                provenance = record
        if not fingerprint:
            found = _FINGERPRINT_RE.search(text)
            if found:
                fingerprint = found.group(1).lower()
    if not fingerprint:
        candidate = str(provenance.get("data_sha256") or "").lower()
        if re.fullmatch(r"[0-9a-f]{64}", candidate):
            fingerprint = candidate
    return FigureInfo(path=name, fingerprint=fingerprint, provenance=provenance)


def read_figure(path: Any) -> FigureInfo:
    """The fingerprint and provenance record stored in a figure file.

    Works for PNG, SVG, PDF, TIFF and JPEG files saved by XSTARS 1.7 or
    later. A file without them gives a ``FigureInfo`` with an empty
    ``fingerprint``; a file that cannot be read raises ``VerifyError``.
    """
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise VerifyError(f"Cannot read {path}: {exc.strerror or exc}") from exc
    return _read_figure_bytes(data, str(path))


# ---------------------------------------------------------------------------
# Workbooks
# ---------------------------------------------------------------------------

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
# Built-in number formats that show a date or a time.
_DATE_FORMAT_IDS = frozenset([*range(14, 23), *range(27, 37), *range(45, 48), *range(50, 59)])
_CELL_REF_RE = re.compile(r"([A-Za-z]{1,3})(\d{1,7})")
_RANGE_RE = re.compile(r"\$?([A-Za-z]{1,3})\$?(\d{1,7})(?::\$?([A-Za-z]{1,3})\$?(\d{1,7}))?")


@dataclass
class _Sheet:
    name: str
    cells: dict[tuple[int, int], str]  # (row, column), 0-based -> canonical text, non-empty only

    def bounds(self) -> tuple[int, int, int, int] | None:
        if not self.cells:
            return None
        rows = [row for row, _ in self.cells]
        columns = [column for _, column in self.cells]
        return min(rows), min(columns), max(rows), max(columns)


def _column_index(letters: str) -> int:
    index = 0
    for letter in letters.upper():
        index = index * 26 + (ord(letter) - 64)
    return index - 1


def _column_letters(index: int) -> str:
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def _a1(r0: int, c0: int, r1: int, c1: int) -> str:
    first = f"{_column_letters(c0)}{r0 + 1}"
    last = f"{_column_letters(c1)}{r1 + 1}"
    return first if first == last else f"{first}:{last}"


def _parse_range(text: str) -> tuple[int, int, int, int] | None:
    match = _RANGE_RE.fullmatch(str(text or "").strip())
    if not match:
        return None
    c0, r0 = _column_index(match.group(1)), int(match.group(2)) - 1
    c1 = _column_index(match.group(3)) if match.group(3) else c0
    r1 = int(match.group(4)) - 1 if match.group(4) else r0
    return min(r0, r1), min(c0, c1), max(r0, r1), max(c0, c1)


def _parse_xml(data: bytes) -> ElementTree.Element:
    # Workbook parts never declare a DTD; refusing one keeps entity tricks out.
    if b"<!DOCTYPE" in data[:4096] or b"<!ENTITY" in data[:4096]:
        raise VerifyError("The workbook contains XML this reader does not accept.")
    try:
        return ElementTree.fromstring(data)
    except ElementTree.ParseError as exc:
        raise VerifyError(f"The workbook is damaged: {exc}") from exc


def _is_date_format(code: str) -> bool:
    code = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", code)
    return bool(re.search(r"[dmyhs]", code, re.IGNORECASE))


def _serial_to_datetime(serial: float, date1904: bool) -> datetime:
    epoch = datetime(1904, 1, 1) if date1904 else datetime(1899, 12, 30)
    return epoch + timedelta(milliseconds=round(serial * 86_400_000))


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = _parse_xml(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    strings = []
    for item in root.findall(f"{_NS}si"):
        # Phonetic runs (rPh) are reading aids, not cell text.
        parts = [node.text or "" for node in item.iter(f"{_NS}t")
                 if node not in _phonetic_text(item)]
        strings.append("".join(parts))
    return strings


def _phonetic_text(item: ElementTree.Element) -> set[ElementTree.Element]:
    return {node for run in item.findall(f"{_NS}rPh") for node in run.iter(f"{_NS}t")}


def _date_styles(archive: zipfile.ZipFile) -> set[int]:
    """Indexes of cell styles whose number format shows a date or time."""
    try:
        root = _parse_xml(archive.read("xl/styles.xml"))
    except KeyError:
        return set()
    custom = {}
    for node in root.findall(f"{_NS}numFmts/{_NS}numFmt"):
        try:
            custom[int(node.get("numFmtId", ""))] = node.get("formatCode", "")
        except ValueError:
            continue
    styles = set()
    for index, node in enumerate(root.findall(f"{_NS}cellXfs/{_NS}xf")):
        try:
            format_id = int(node.get("numFmtId", "0"))
        except ValueError:
            continue
        if format_id in custom:
            if _is_date_format(custom[format_id]):
                styles.add(index)
        elif format_id in _DATE_FORMAT_IDS:
            styles.add(index)
    return styles


def _cell_value(cell: ElementTree.Element, strings: list[str], date_styles: set[int],
                date1904: bool) -> Any:
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        return "".join(node.text or "" for node in cell.iter(f"{_NS}t"))
    node = cell.find(f"{_NS}v")
    text = node.text if node is not None else None
    if text is None or text == "":
        return None
    if kind == "s":
        try:
            return strings[int(text)]
        except (ValueError, IndexError):
            return None
    if kind == "str":
        return text
    if kind == "b":
        return text.strip() in ("1", "true")
    if kind == "e":
        return None  # an error value (#N/A, #DIV/0!) has no data
    if kind == "d":
        try:
            return datetime.fromisoformat(text.strip().rstrip("Z"))
        except ValueError:
            return text
    try:
        number = float(text)
    except ValueError:
        return text
    try:
        if int(cell.get("s", "0")) in date_styles:
            return _serial_to_datetime(number, date1904)
    except (ValueError, OverflowError):
        pass
    return number


def _read_xlsx(path: Path) -> tuple[list[_Sheet], list[tuple[str, bytes]]]:
    """Sheets (visible order) and embedded pictures of an .xlsx/.xlsm file."""
    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise VerifyError(f"Cannot read {path}: not an .xlsx workbook ({exc}).") from exc
    with archive:
        try:
            workbook = _parse_xml(archive.read("xl/workbook.xml"))
            relations = _parse_xml(archive.read("xl/_rels/workbook.xml.rels"))
        except KeyError as exc:
            raise VerifyError(f"Cannot read {path}: not an .xlsx workbook.") from exc
        targets = {node.get("Id"): node.get("Target", "")
                   for node in relations.findall(f"{_PKG_REL_NS}Relationship")}
        properties = workbook.find(f"{_NS}workbookPr")
        date1904 = properties is not None and properties.get("date1904") in ("1", "true")
        strings = _shared_strings(archive)
        date_styles = _date_styles(archive)
        sheets = []
        for node in workbook.findall(f"{_NS}sheets/{_NS}sheet"):
            target = targets.get(node.get(f"{_REL_NS}id"), "")
            if not target:
                continue
            part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            try:
                data = archive.read(part)
            except KeyError:
                continue  # chart sheets and the like
            sheet = _Sheet(node.get("name", ""), {})
            if b"<sheetData" in data:
                _read_sheet(data, sheet, strings, date_styles, date1904)
            sheets.append(sheet)
        pictures = [(name, archive.read(name)) for name in archive.namelist()
                    if name.startswith("xl/media/")
                    and name.lower().endswith(FIGURE_SUFFIXES)]
    return sheets, pictures


def _read_sheet(data: bytes, sheet: _Sheet, strings: list[str], date_styles: set[int],
                date1904: bool) -> None:
    root = _parse_xml(data)
    row_index = -1
    for row in root.iterfind(f"{_NS}sheetData/{_NS}row"):
        try:
            row_index = int(row.get("r", "")) - 1
        except ValueError:
            row_index += 1
        column_index = -1
        for cell in row.iterfind(f"{_NS}c"):
            reference = _CELL_REF_RE.fullmatch(cell.get("r", ""))
            column_index = _column_index(reference.group(1)) if reference else column_index + 1
            text = canonical_cell(_cell_value(cell, strings, date_styles, date1904))
            if text:
                sheet.cells[(row_index, column_index)] = text


def _read_delimited(path: Path) -> list[_Sheet]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle, delimiter=delimiter))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise VerifyError(f"Cannot read {path}: {exc}") from exc
    sheet = _Sheet("", {})
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            text = canonical_cell(value)
            if text:
                sheet.cells[(row_index, column_index)] = text
    return [sheet]


def _read_workbook(path: Path) -> tuple[list[_Sheet], list[tuple[str, bytes]]]:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        return _read_delimited(path), []
    if suffix in (".xlsx", ".xlsm"):
        return _read_xlsx(path)
    raise VerifyError(
        f"Cannot read {path}: use an .xlsx, .xlsm, .csv or .tsv file "
        "(save an .xls workbook as .xlsx first)."
    )


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _range_fingerprint(sheet: _Sheet, box: tuple[int, int, int, int]) -> str:
    """Fingerprint of the cells in *box*, as ``data_fingerprint`` gives it."""
    r0, c0, r1, c1 = box
    inside = [(row, column) for row, column in sheet.cells
              if r0 <= row <= r1 and c0 <= column <= c1]
    if not inside:
        return ""
    last_row = max(row for row, _ in inside)
    last_column = max(column for _, column in inside)
    digest = hashlib.sha256()
    for row in range(r0, last_row + 1):
        line = "\t".join(sheet.cells.get((row, column), "") for column in range(c0, last_column + 1))
        digest.update((line + "\n").encode("utf-8"))
    return digest.hexdigest()


def _search_sheet(sheet: _Sheet, target: bytes, deadline: float) -> tuple[list[str], bool]:
    """Every smallest range of *sheet* whose fingerprint is *target*.

    Returns the ranges and whether the whole sheet was searched. A selection
    is found whatever blank rows or columns it had at its bottom or right;
    its first row must hold at least one cell (a header).
    """
    bounds = sheet.bounds()
    if bounds is None:
        return [], True
    top, left, bottom, right = bounds
    height, width = bottom - top + 1, right - left + 1
    if height * width > _MAX_SEARCH_CELLS:
        return [], False
    grid = [[sheet.cells.get((top + row, left + column), "") for column in range(width)]
            for row in range(height)]
    found: list[str] = []
    for c0 in range(width):
        for c1 in range(c0, width):
            if time.monotonic() > deadline:
                return found, False
            lines = [("\t".join(row[c0:c1 + 1]) + "\n").encode("utf-8") for row in grid]
            has_cell = [any(row[c0:c1 + 1]) for row in grid]
            in_last_column = [bool(row[c1]) for row in grid]
            if not any(in_last_column):
                continue
            for r0 in range(height):
                if not has_cell[r0]:
                    continue
                if time.monotonic() > deadline:
                    return found, False
                digest = hashlib.sha256()
                last_column_used = False
                for r1 in range(r0, height):
                    digest.update(lines[r1])
                    last_column_used = last_column_used or in_last_column[r1]
                    if has_cell[r1] and last_column_used and digest.digest() == target:
                        found.append(_a1(top + r0, left + c0, top + r1, left + c1))
    return found, True


@dataclass(frozen=True)
class Match:
    """A range that holds the figure's data."""

    sheet: str  # "" for a .csv or .tsv file
    range: str  # A1 style, the smallest range with that table, e.g. "A1:C7"

    def __str__(self) -> str:
        return f"{self.sheet}!{self.range}" if self.sheet else self.range

    def to_dict(self) -> dict[str, str]:
        return {"sheet": self.sheet, "range": self.range}


@dataclass(frozen=True)
class VerifyResult:
    """The outcome of checking one figure against one workbook.

    ``status`` is one of:

    - ``"match"``: ``matches`` lists where the figure's table is.
    - ``"changed"``: the workbook is the figure's (it holds the figure as a
      picture, or the figure names it), but no range holds that table now.
    - ``"no_match"``: nothing ties the workbook to the figure.
    - ``"no_fingerprint"``: the figure file carries no fingerprint.
    - ``"unsupported_rule"``: the fingerprint uses a rule this version does
      not know.

    ``complete`` is False when a sheet was too large to search in the time
    allowed; a range may then have been missed.
    """

    status: str
    figure: FigureInfo
    workbook: str
    matches: tuple[Match, ...] = ()
    pictures: int = 0  # pictures in the workbook that carry the fingerprint
    complete: bool = True
    notes: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == MATCH

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "workbook": self.workbook,
            "matches": [match.to_dict() for match in self.matches],
            "pictures": self.pictures,
            "complete": self.complete,
            "notes": list(self.notes),
            "figure": self.figure.to_dict(),
        }

    def describe(self) -> str:
        """The result in plain words, one fact per line."""
        name = Path(self.workbook).name if self.workbook else "the workbook"
        figure = Path(self.figure.path).name
        if self.status == NO_FINGERPRINT:
            lines = [f"{figure} carries no XSTARS data fingerprint.",
                     "Only files saved by XSTARS 1.7 or later have one; a screenshot or a "
                     "copy re-saved by another program loses it."]
        elif self.status == UNSUPPORTED_RULE:
            lines = [f"{figure} uses fingerprint rule {self.figure.rule}, "
                     "which this version of XSTARS does not know."]
        elif self.status == MATCH:
            where = ", ".join(str(match) for match in self.matches)
            lines = [f"MATCH: the data of {figure} is in {name}, {where}."]
        elif self.status == CHANGED:
            lines = [f"CHANGED: {name} belongs to {figure}, but its cells no longer hold "
                     "the table the figure was drawn from."]
        else:
            lines = [f"NO MATCH: {name} does not hold the data of {figure}."]
        lines += list(self.notes)
        return "\n".join(lines)


def _figure_info(figure: Any) -> FigureInfo:
    return figure if isinstance(figure, FigureInfo) else read_figure(figure)


def verify_figure(figure: Any, workbook: Any, *, sheet: str | None = None,
                  cell_range: str | None = None, time_limit: float = 10.0) -> VerifyResult:
    """Check whether *workbook* holds the table *figure* was drawn from.

    *figure* is a file path (or a ``FigureInfo`` from ``read_figure``);
    *workbook* an ``.xlsx``, ``.xlsm``, ``.csv`` or ``.tsv`` file. The cells
    are read from the file, so Excel is not needed, and formulas count with
    the result that was last saved.

    The range the figure names (figures from 1.7 record sheet and range) is
    tried first; then every range of every sheet, for at most *time_limit*
    seconds. Give *sheet* to look at one sheet only and *cell_range* (A1
    style, with *sheet* unless the workbook has one sheet) to check exactly
    one range.
    """
    info = _figure_info(figure)
    path = Path(workbook)
    if not info.fingerprint:
        return VerifyResult(NO_FINGERPRINT, info, str(path))
    if info.rule != RULE:
        return VerifyResult(UNSUPPORTED_RULE, info, str(path))
    sheets, pictures = _read_workbook(path)
    target = bytes.fromhex(info.fingerprint)
    notes: list[str] = []

    if sheet is not None:
        chosen = [item for item in sheets if item.name == sheet]
        if not chosen:
            names = ", ".join(item.name for item in sheets) or "none"
            raise VerifyError(f"{path.name} has no sheet named {sheet!r} (sheets: {names}).")
    else:
        chosen = sheets

    matches: list[Match] = []
    complete = True
    if cell_range is not None:
        box = _parse_range(cell_range)
        if box is None:
            raise VerifyError(f"{cell_range!r} is not an A1 range such as A1:C7.")
        if len(chosen) != 1:
            raise VerifyError("Give the sheet name together with a range.")
        if _range_fingerprint(chosen[0], box) == info.fingerprint:
            matches.append(Match(chosen[0].name, _a1(*box)))
    else:
        # 1. The place the figure itself names.
        named_box = _parse_range(info.source_range)
        named = [item for item in chosen if item.name == info.source_sheet]
        named_ok = False
        if named_box is not None and len(named) == 1:
            named_ok = _range_fingerprint(named[0], named_box) == info.fingerprint
        # 2. Every range, so a table that was moved or copied is found too.
        deadline = time.monotonic() + max(0.0, float(time_limit))
        ordered = named + [item for item in chosen if item not in named]
        for item in ordered:
            ranges, searched = _search_sheet(item, target, deadline)
            complete = complete and searched
            matches += [Match(item.name, found) for found in ranges]
        if named_ok and not any(match.sheet == named[0].name for match in matches):
            matches.insert(0, Match(named[0].name, _a1(*named_box)))  # type: ignore[misc]
        if named_box is not None and named and not named_ok and info.source_range:
            where = f"{info.source_sheet}!{info.source_range}"
            if matches:
                notes.append(f"The figure was drawn from {where}; the table is no longer there.")
            else:
                notes.append(f"The figure was drawn from {where}; "
                             "those cells have changed since.")

    carried = 0
    for name, data in pictures:
        try:
            if _read_figure_bytes(data, name).fingerprint == info.fingerprint:
                carried += 1
        except VerifyError:
            continue
    if carried:
        notes.append(f"The workbook holds {carried} picture{'s' if carried != 1 else ''} "
                     "with this fingerprint.")
    if not complete and not matches:
        notes.append("A sheet was too large to search completely; "
                     "name the sheet and range to check them directly.")
    if not any(item.cells for item in sheets) and path.suffix.lower() in (".xlsx", ".xlsm"):
        notes.append("The workbook has no saved cell values.")

    if matches:
        status = MATCH
    elif carried or (info.source_workbook and info.source_workbook == path.name
                     and any(item.name == info.source_sheet for item in sheets)):
        status = CHANGED
    else:
        status = NO_MATCH
    return VerifyResult(status, info, str(path), tuple(matches), carried, complete, tuple(notes))


def find_source(figure: Any, folder: Any, *, recursive: bool = True,
                time_limit: float = 5.0) -> list[VerifyResult]:
    """Workbooks under *folder* that hold, or once held, the figure's data.

    Every ``.xlsx``, ``.xlsm``, ``.csv`` and ``.tsv`` file is checked with
    ``verify_figure`` (*time_limit* seconds each). Results with status
    ``"match"`` come first, then ``"changed"``; files that do not match or
    cannot be read are left out. Excel's lock files (``~$name.xlsx``) are
    skipped.
    """
    info = _figure_info(figure)
    root = Path(folder)
    if not root.is_dir():
        raise VerifyError(f"{folder} is not a folder.")
    if not info.fingerprint or info.rule != RULE:
        return []
    paths = root.rglob("*") if recursive else root.glob("*")
    results = []
    for path in sorted(paths):
        if path.suffix.lower() not in WORKBOOK_SUFFIXES or path.name.startswith(("~$", ".")):
            continue
        if not path.is_file():
            continue
        try:
            result = verify_figure(info, path, time_limit=time_limit)
        except VerifyError:
            continue
        if result.status in (MATCH, CHANGED):
            results.append(result)
    results.sort(key=lambda result: (result.status != MATCH, result.workbook))
    return results


# ---------------------------------------------------------------------------
# Command line: xstars verify
# ---------------------------------------------------------------------------


def _describe_figure(info: FigureInfo) -> str:
    record = info.provenance
    lines = [f"Figure: {Path(info.path).name}"]
    if not info.fingerprint:
        lines.append("  no XSTARS data fingerprint")
        return "\n".join(lines)
    lines.append(f"  fingerprint: {info.fingerprint} ({info.rule})")
    labels = (
        ("generator", "made by"),
        ("analysis_version", "analysis rules"),
        ("preset", "preset"),
        ("test", "test"),
        ("test_choice", "test chosen by"),
        ("control_group", "control group"),
        ("alpha", "alpha"),
        ("fit", "curve fit"),
    )
    for key, label in labels:
        if record.get(key) not in (None, ""):
            lines.append(f"  {label}: {record[key]}")
    place = "!".join(part for part in (info.source_sheet, info.source_range) if part)
    if info.source_workbook or place:
        lines.append("  drawn from: " + ", ".join(
            part for part in (info.source_workbook, place) if part))
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    """``xstars verify``: 0 = match, 1 = no match, 2 = a file could not be read."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="xstars verify",
        description="Trace a figure saved by XSTARS back to the workbook it was drawn from. "
                    "Workbooks are read from the file; Excel is not needed.",
    )
    parser.add_argument("figure", help="PNG, SVG, PDF, TIFF or JPEG file saved by XSTARS")
    parser.add_argument("workbook", nargs="?",
                        help=".xlsx, .xlsm, .csv or .tsv file to check; leave out to "
                             "only show what the figure records")
    parser.add_argument("--search", metavar="FOLDER",
                        help="look through every workbook in FOLDER (and its subfolders)")
    parser.add_argument("--sheet", help="look at this sheet only")
    parser.add_argument("--range", dest="cell_range", metavar="A1:C7",
                        help="check exactly this range (with --sheet)")
    parser.add_argument("--time-limit", type=float, default=None, metavar="SECONDS",
                        help="longest search per workbook (default 10, or 5 with --search)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    options = parser.parse_args(arguments)
    if options.workbook and options.search:
        parser.error("give a workbook or --search FOLDER, not both")

    try:
        info = read_figure(options.figure)
        if options.search:
            results = find_source(info, options.search, time_limit=options.time_limit or 5.0)
        elif options.workbook:
            results = [verify_figure(info, options.workbook, sheet=options.sheet,
                                     cell_range=options.cell_range,
                                     time_limit=options.time_limit or 10.0)]
        else:
            results = []
    except VerifyError as exc:
        if options.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Error: {exc}")
        return 2

    if options.json:
        print(json.dumps({"figure": info.to_dict(),
                          "results": [result.to_dict() for result in results]},
                         ensure_ascii=False, indent=2))
    else:
        print(_describe_figure(info))
        if options.search:
            print()
            if not info.fingerprint:
                pass
            elif not results:
                print(f"NO MATCH: no workbook under {options.search} holds this figure's data.")
            for result in results:
                print(f"{result.workbook}")
                print("  " + result.describe().replace("\n", "\n  "))
        for result in results if not options.search else []:
            print()
            print(result.describe())

    if not options.workbook and not options.search:
        return 0 if info.fingerprint else 1
    return 0 if any(result.ok for result in results) else 1
