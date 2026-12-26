"""Long ↔ wide tables (Transform Data, from 1.8).

XSTARS reads *wide* tables: one column per group, replicates below, and for a
grouped chart a first column that names each row's cluster. Many instruments,
R and other software write *long* tables instead: one row per measurement,
with the group (and any other factor) in a column of its own.

These functions turn one into the other on plain rows of cells, header row
first, so every host (Excel on Windows and Mac, WPS) and the tests share them.
Cells are copied as they are; nothing is calculated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any

LONG_TO_WIDE = "long_to_wide"
WIDE_TO_LONG = "wide_to_long"
MODES = (LONG_TO_WIDE, WIDE_TO_LONG)

GROUP_HEADER = "Group"
VALUE_HEADER = "Value"
REPLICATE_HEADER = "Replicate"


@dataclass(frozen=True)
class LongLayout:
    """Which columns of a long table hold what (0-based column numbers).

    ``groups`` become the wide table's columns, ``values`` fill them.
    ``rows`` (optional) becomes the first column of a grouped table, one
    block of rows per level. ``pair_by`` (optional, a mouse, patient or
    replicate number) puts values with the same ID on the same row, so paired
    data stay paired; without it values are stacked in the order they come.
    """

    groups: int
    values: int
    rows: int | None = None
    pair_by: int | None = None
    bio: int | None = None  # biological replicate ID (SuperPlot wide table)
    tech: int | None = None  # optional technical replicate ID

    def columns(self) -> list[int]:
        used = [self.groups, self.values, self.rows, self.pair_by, self.bio, self.tech]
        return [column for column in used if column is not None]


@dataclass(frozen=True)
class ReshapeChoice:
    """What the Transform Data window asked for."""

    mode: str
    layout: LongLayout | None = None  # long → wide
    first_column_names: bool = False  # wide → long: first column names the rows
    replicate: bool = False  # wide → long: add each value's row number
    superplot: bool = False  # wide → long: row 2 is the biological replicate ID

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"Unknown reshape mode: {self.mode!r}")
        if self.mode == LONG_TO_WIDE and self.layout is None:
            raise ValueError("Long → wide needs the group and value columns.")


# ----------------------------------------------------------------------
# Cells
# ----------------------------------------------------------------------


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or is_blank(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def name_text(value: Any) -> str:
    """A cell as a name: 3.0 from a sheet reads "3", a date "2026-12-22"."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat(sep=" ") if value.time() != time() else value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _cell(value: Any) -> Any:
    """A cell for the output: blanks become empty cells, numbers stay numbers."""
    if is_blank(value):
        return None
    if isinstance(value, str):
        return value.strip()
    return value


def _table(values: Sequence[Sequence[Any]]) -> tuple[list[str], list[list[Any]]]:
    rows = [list(row) for row in values]
    if len(rows) < 2 or not rows[0]:
        raise ValueError("Select the table with its header row and at least one row of data.")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("The selection must be a rectangle of cells.")
    headers = [name_text(cell) if not is_blank(cell) else "" for cell in rows[0]]
    body = [row for row in rows[1:] if not all(is_blank(cell) for cell in row)]
    if not body:
        raise ValueError("The selection has no data below the header row.")
    return headers, body


def headers_of(values: Sequence[Sequence[Any]]) -> list[str]:
    """Column names for the window's lists ("Column 3" for a blank header)."""
    if not values or not values[0]:
        return []
    return [
        name_text(cell) if not is_blank(cell) else f"Column {index + 1}"
        for index, cell in enumerate(values[0])
    ]


def _is_text_column(column: list[Any]) -> bool:
    """XSTARS's label-column rule: more than half the cells are not numbers."""
    return sum(_number(cell) is None for cell in column) > len(column) // 2


def _is_factor_like(column: list[Any]) -> bool:
    """Whole numbers used as names: doses or days that repeat a lot, or
    replicate numbers 1, 2, 3, … that start again for each group."""
    numbers = [_number(cell) for cell in column if not is_blank(cell)]
    if not numbers or any(number is None for number in numbers):
        return False
    whole = [float(number) for number in numbers if number is not None]
    if not all(number.is_integer() for number in whole):
        return False
    distinct = set(whole)
    # A few levels, each on several rows: doses, days. Counts in a wide table
    # (colonies, cells per field) take many more values than that.
    if len(distinct) <= 6 and len(distinct) * 2 <= len(whole):
        return True
    return len(distinct) < len(whole) and distinct <= set(map(float, range(1, len(distinct) + 1)))


def _columns(body: list[list[Any]]) -> list[list[Any]]:
    return [list(column) for column in zip(*body)]


# ----------------------------------------------------------------------
# Guessing
# ----------------------------------------------------------------------


def looks_long(values: Sequence[Sequence[Any]]) -> bool:
    """Whether a selection reads as a long table rather than XSTARS's wide one.

    Long: the last numeric column holds the values, and every other column is
    a factor (names, or whole numbers that repeat), at least one of them names
    that repeat. A wide table with a label column (WB proteins, grouped-chart
    clusters) has two or more measurement columns, so it is not long.
    """
    try:
        _headers, body = _table(values)
    except ValueError:
        return False
    if len(body) < 2 or len(body[0]) < 2:
        return False
    columns = _columns(body)
    numeric = [i for i, column in enumerate(columns) if not _is_text_column(column)]
    if not numeric:
        return False
    value_column = numeric[-1]
    text_repeats = False
    for index, column in enumerate(columns):
        if index == value_column:
            continue
        if _is_text_column(column):
            names = [name_text(cell) for cell in column if not is_blank(cell)]
            text_repeats = text_repeats or len(set(names)) < len(names)
        elif not _is_factor_like(column):
            return False
    return text_repeats


def _unique(keys: list[tuple[str, ...]]) -> bool:
    return len(set(keys)) == len(keys)


def guess_long_layout(values: Sequence[Sequence[Any]]) -> LongLayout:
    """The window's first guess at which column is which in a long table."""
    _headers, body = _table(values)
    columns = _columns(body)
    numeric = [i for i, column in enumerate(columns) if not _is_text_column(column)]
    value_column = numeric[-1] if numeric else len(columns) - 1
    factors = [i for i in range(len(columns)) if i != value_column]
    if not factors:
        raise ValueError("A long table needs a group column next to the values.")
    def keys(*picked: int) -> list[tuple[str, ...]]:
        return [
            tuple(name_text(row[i]) for i in picked)
            for row in body
            if not is_blank(row[value_column])
        ]

    # Groups: names that repeat (a sample ID that never repeats is not one),
    # the ones nearest to the values.
    repeating = [i for i in factors if not _unique(keys(i))]
    text = [i for i in repeating if _is_text_column(columns[i])]
    groups = (text or repeating or factors)[-1]
    rest = [i for i in factors if i != groups]

    # A row factor repeats within a group (clusters of a grouped chart); an ID
    # does not once the row factor is known (each mouse once per group).
    row_candidates = [i for i in rest if not _unique(keys(i, groups))]
    row_candidates.sort(key=lambda i: (
        not _is_text_column(columns[i]),
        len({name_text(cell) for cell in columns[i]}),
    ))
    rows = row_candidates[0] if row_candidates else None
    headers = headers_of(values)
    bio = None
    tech = None
    for index, header in enumerate(headers):
        key = header.strip().lower()
        if key in {"bio", "biological replicate", "biological replicates",
                   "生物学重复"}:
            bio = index
        elif key in {"tech", "technical replicate", "technical replicates",
                     "技术重复", "field", "fov", "视野"}:
            tech = index
    if bio is not None:
        groups = next(
            (i for i, header in enumerate(headers)
             if header.strip().lower() in {"group", "groups", "组", "treatment", "处理"}),
            groups,
        )
        value_from_header = next(
            (i for i, header in enumerate(headers)
             if header.strip().lower() in {"value", "values", "数值"}),
            value_column,
        )
        return LongLayout(
            groups=groups, values=value_from_header, bio=bio, tech=tech,
        )
    pair_by = None
    for candidate in rest:
        if candidate == rows:
            continue
        picked = (candidate, groups) if rows is None else (candidate, rows, groups)
        # An ID pairs only if it comes back in another group (a mouse measured
        # before and after); a well or sample number used once does not.
        if _unique(keys(*picked)) and not _unique(keys(candidate)):
            pair_by = candidate
            break
    return LongLayout(groups=groups, values=value_column, rows=rows, pair_by=pair_by)


# ----------------------------------------------------------------------
# Long → wide
# ----------------------------------------------------------------------


def long_to_wide(values: Sequence[Sequence[Any]], layout: LongLayout) -> list[list[Any]]:
    """A long table as XSTARS's wide one, header row first.

    One column per group, in the order the groups first appear. With
    ``layout.rows`` the first column names each row's level, one block of
    rows per level (the grouped-chart layout). With ``layout.pair_by`` values
    with the same ID share a row; otherwise they are stacked in order.
    """
    headers, body = _table(values)
    width = len(headers)
    used = layout.columns()
    if any(not 0 <= column < width for column in used):
        raise ValueError("A chosen column is outside the selection.")
    if len(set(used)) != len(used):
        raise ValueError("Choose a different column for each role.")
    if layout.bio is not None:
        return _long_to_superplot_wide(headers, body, layout)

    def header(column: int) -> str:
        return headers[column] or f"Column {column + 1}"

    group_levels: dict[str, None] = {}
    row_levels: dict[str, None] = {}
    blocks: dict[str, dict[str, dict[str, Any]]] = {}  # row level → key → group → cell
    counts: dict[tuple[str, str], int] = {}
    for number, row in enumerate(body, start=2):
        value = row[layout.values]
        if is_blank(value):
            continue
        if is_blank(row[layout.groups]):
            raise ValueError(f"Row {number} has a value but no {header(layout.groups)}.")
        group = name_text(row[layout.groups])
        level = ""
        if layout.rows is not None:
            if is_blank(row[layout.rows]):
                raise ValueError(f"Row {number} has a value but no {header(layout.rows)}.")
            level = name_text(row[layout.rows])
        if layout.pair_by is not None:
            if is_blank(row[layout.pair_by]):
                raise ValueError(f"Row {number} has a value but no {header(layout.pair_by)}.")
            key = name_text(row[layout.pair_by])
        else:
            occurrence = counts.get((level, group), 0)
            counts[(level, group)] = occurrence + 1
            key = str(occurrence)
        group_levels.setdefault(group)
        row_levels.setdefault(level)
        block = blocks.setdefault(level, {}).setdefault(key, {})
        if group in block:  # only an ID can repeat; stacked keys never do
            where = f" at {level}" if level else ""
            id_name = header(layout.pair_by) if layout.pair_by is not None else "Row"
            raise ValueError(f"{id_name} {key} has two values in {group}{where}.")
        block[group] = _cell(value)
    if not group_levels:
        raise ValueError(f"The {header(layout.values)} column has no values.")

    groups = list(group_levels)
    first = [header(layout.rows)] if layout.rows is not None else []
    table: list[list[Any]] = [first + groups]
    for level in row_levels:
        for cells in blocks[level].values():
            names = [level] if layout.rows is not None else []
            table.append(names + [cells.get(group) for group in groups])
    return table


# ----------------------------------------------------------------------
# Wide → long
# ----------------------------------------------------------------------


def first_column_is_names(values: Sequence[Sequence[Any]]) -> bool:
    """XSTARS's rule for a label column (proteins, genes, clusters)."""
    try:
        _headers, body = _table(values)
    except ValueError:
        return False
    return len(body[0]) >= 2 and _is_text_column([row[0] for row in body])


def _long_to_superplot_wide(
    headers: list[str], body: list[list[Any]], layout: LongLayout
) -> list[list[Any]]:
    """Long nested table → SuperPlot wide: group row, bio ID row, technical rows."""
    def header(column: int) -> str:
        return headers[column] or f"Column {column + 1}"

    columns: list[tuple[str, str]] = []
    stacked: dict[tuple[str, str], list[Any]] = {}
    missing_bio = False
    for number, row in enumerate(body, start=2):
        value = row[layout.values]
        if is_blank(value):
            continue
        if is_blank(row[layout.groups]):
            raise ValueError(f"Row {number} has a value but no {header(layout.groups)}.")
        if layout.bio is None or is_blank(row[layout.bio]):
            missing_bio = True
            raise ValueError(
                f"Row {number} has a value but no biological replicate ID. "
                "XSTARS does not guess which rows belong together."
            )
        group = name_text(row[layout.groups])
        bio = name_text(row[layout.bio])
        key = (group, bio)
        if key not in stacked:
            columns.append(key)
            stacked[key] = []
        stacked[key].append(_cell(value))
    if missing_bio:
        raise ValueError("Every measurement needs a biological replicate ID.")
    if not columns:
        raise ValueError(f"The {header(layout.values)} column has no values.")
    height = max(len(stacked[key]) for key in columns)
    table: list[list[Any]] = [
        [group for group, _bio in columns],
        [bio for _group, bio in columns],
    ]
    for index in range(height):
        table.append([
            stacked[key][index] if index < len(stacked[key]) else None
            for key in columns
        ])
    return table


def superplot_wide_to_long(values: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """SuperPlot wide table → long Group, Bio, Value. Does not average."""
    rows = [list(row) for row in values]
    if len(rows) < 3 or not rows[0]:
        raise ValueError(
            "A SuperPlot wide table needs a group row, a biological replicate "
            "row, and technical measurements."
        )
    width = len(rows[0])
    groups: list[str] = []
    last = ""
    for cell in rows[0]:
        name = name_text(cell) if not is_blank(cell) else ""
        if name:
            last = name
        groups.append(last)
    bios = [name_text(cell) if not is_blank(cell) else "" for cell in rows[1]]
    table: list[list[Any]] = [[GROUP_HEADER, "Bio", VALUE_HEADER]]
    for column in range(width):
        if not groups[column] and not bios[column]:
            continue
        if not bios[column]:
            if any(not is_blank(row[column]) for row in rows[2:] if column < len(row)):
                raise ValueError(
                    f"Column {column + 1} has measurements but no biological replicate ID."
                )
            continue
        for row in rows[2:]:
            cell = row[column] if column < len(row) else None
            if is_blank(cell):
                continue
            table.append([groups[column], bios[column], _cell(cell)])
    if len(table) == 1:
        raise ValueError("The selection has no values to stack.")
    return table


def wide_to_long(
    values: Sequence[Sequence[Any]],
    *,
    first_column_names: bool = False,
    replicate: bool = False,
    superplot: bool = False,
) -> list[list[Any]]:
    """XSTARS's wide table as a long one, header row first.

    Columns: [Replicate,] [row names,] Group, Value. One row per filled
    cell, row level by row level, then group by group, then down the rows.
    ``replicate`` numbers the rows (within each row level) so that paired
    values can be paired again.
    """
    if superplot:
        return superplot_wide_to_long(values)
    headers, body = _table(values)
    start = 1 if first_column_names else 0
    if len(headers) - start < 1:
        raise ValueError("The selection has no value columns.")
    names = [
        headers[i] or f"Column {i + 1}" for i in range(len(headers))
    ]
    levels: dict[str, list[list[Any]]] = {}
    for row in body:
        level = name_text(row[0]) if first_column_names and not is_blank(row[0]) else ""
        if first_column_names and not level:
            if all(is_blank(cell) for cell in row[1:]):
                continue
            raise ValueError("Every row with values needs a name in the first column.")
        levels.setdefault(level, []).append(row)

    header: list[Any] = []
    if replicate:
        header.append(REPLICATE_HEADER)
    if first_column_names:
        header.append(names[0])
    header += [GROUP_HEADER, VALUE_HEADER]
    table: list[list[Any]] = [header]
    for level, rows in levels.items():
        for column in range(start, len(headers)):
            if not headers[column] and all(is_blank(row[column]) for row in rows):
                continue  # an empty, unnamed column at the edge of the selection
            for number, row in enumerate(rows, start=1):
                if is_blank(row[column]):
                    continue
                cells: list[Any] = [number] if replicate else []
                if first_column_names:
                    cells.append(level)
                table.append(cells + [names[column], _cell(row[column])])
    if len(table) == 1:
        raise ValueError("The selection has no values to stack.")
    return table


def reshape(values: Sequence[Sequence[Any]], choice: ReshapeChoice) -> list[list[Any]]:
    """Run what the window asked for."""
    if choice.mode == LONG_TO_WIDE:
        assert choice.layout is not None
        return long_to_wide(values, choice.layout)
    return wide_to_long(
        values,
        first_column_names=choice.first_column_names,
        replicate=choice.replicate,
        superplot=choice.superplot,
    )


def title(choice: ReshapeChoice) -> str:
    return "Wide Data" if choice.mode == LONG_TO_WIDE else "Long Data"
