"""A small stand-in for xlwings: one Excel with workbooks, cells and pictures."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pandas as pd

from xstars.application.contracts import cell_to_a1

COLUMN_WIDTH, ROW_HEIGHT, LAST_COLUMN = 65.0, 15.0, 16384


class Range:
    def __init__(self, sheet: Sheet, first: tuple[int, int], last: tuple[int, int] | None = None):
        self.sheet, (self.row, self.column) = sheet, first
        self._end = last or first
        self._as: Any = None
        self.api = None

    rows = property(lambda self: SimpleNamespace(count=self._end[0] - self.row + 1))
    columns = property(lambda self: SimpleNamespace(count=self._end[1] - self.column + 1))
    count = property(lambda self: self.rows.count * self.columns.count)
    last_cell = property(lambda self: Range(self.sheet, self._end))
    left = property(lambda self: (self.column - 1) * self.sheet.column_width)
    width = property(lambda self: self.columns.count * self.sheet.column_width)
    top = property(lambda self: (self.row - 1) * self.sheet.row_height)

    @property
    def address(self) -> str:
        first, last = cell_to_a1(self.row, self.column), cell_to_a1(*self._end)
        text = first if first == last else f"{first}:{last}"
        return re.sub(r"([A-Z]+)(\d+)", r"$\1$\2", text)

    def __getitem__(self, key: tuple[int, int]) -> Range:
        return Range(self.sheet, (self.row + key[0], self.column + key[1]))

    def _grid(self) -> list[list[Any]]:
        return [[self.sheet.cells.get((r, c)) for c in range(self.column, self._end[1] + 1)]
                for r in range(self.row, self._end[0] + 1)]

    def options(self, convert: Any = None, **options: Any) -> Range:
        copy = Range(self.sheet, (self.row, self.column), self._end)
        copy._as = convert or options
        return copy

    @property
    def value(self) -> Any:
        self.sheet.book.app.check()
        grid = self._grid()
        if self._as is pd.DataFrame:
            return pd.DataFrame(grid[1:], columns=pd.Index(grid[0], dtype=object))
        if self._as == {"ndim": 2}:
            return grid
        return grid[0][0] if self.count == 1 else grid

    @value.setter
    def value(self, values: Any) -> None:
        if not isinstance(values, list):
            values = [[values]]
        elif values and not isinstance(values[0], list):
            values = [values]
        for r, line in enumerate(values):
            for c, cell in enumerate(line):
                key = (self.row + r, self.column + c)
                if cell is None:
                    self.sheet.cells.pop(key, None)
                else:
                    self.sheet.cells[key] = cell

    @property
    def formula(self) -> Any:
        grid = tuple(
            tuple("" if cell is None else str(cell) for cell in row) for row in self._grid())
        return grid[0][0] if self.count == 1 else grid


class Pictures(list):
    def __init__(self, sheet: Sheet):
        super().__init__()
        self.sheet = sheet

    def add(self, figure: Any, *, name: str, left: float, top: float, update: bool = False,
            width: float | None = None, height: float | None = None,
            export_options: Any = None) -> Any:
        assert not any(picture.name == name for picture in self), f"{name} is already there"
        inches = figure.get_size_inches()
        picture = SimpleNamespace(
            name=name, left=left, top=top, width=width or inches[0] * 72,
            height=height or inches[1] * 72, figure=figure, api=None)
        self.append(picture)
        return picture


class Cells(dict[tuple[int, int], Any]):
    """The filled cells by (row, column)."""

    last_cell = SimpleNamespace(row=1048576, column=LAST_COLUMN)


class Sheet:
    def __init__(self, book: Book, name: str):
        self.book, self.name = book, name
        self.row_height, self.column_width = ROW_HEIGHT, COLUMN_WIDTH
        self.cells = Cells()
        self.pictures, self.charts = Pictures(self), []
        self.api = SimpleNamespace(ProtectContents=False)

    def range(self, first: Any, last: tuple[int, int] | None = None) -> Range:
        for _row, column in (first, last or first):
            assert column <= LAST_COLUMN, "outside the sheet"
        return Range(self, first, last)

    @property
    def used_range(self) -> Range:
        rows = [r for r, _ in self.cells] or [1]
        columns = [c for _, c in self.cells] or [1]
        return Range(self, (min(rows), min(columns)), (max(rows), max(columns)))

    def put(self, rows: list[list[Any]], row: int = 1, column: int = 1) -> Range:
        self.range((row, column)).value = rows
        return self.range((row, column), (row + len(rows) - 1, column + len(rows[0]) - 1))


class Sheets(list):
    active = property(lambda self: self[0])


class Books(list):
    active = property(lambda self: self[0])


class Book:
    def __init__(self, app: App, fullname: str, sheets: tuple[str, ...] = ("Sheet1",)):
        self.app, self.fullname = app, fullname
        self.name = fullname.rsplit("/", 1)[-1]
        self.sheets = Sheets(Sheet(self, name) for name in sheets)
        self.selection: Any = self.sheets[0].range((1, 1))


class App:
    def __init__(self) -> None:
        self.books, self.status_bar, self.error = Books(), None, None

    def check(self) -> None:
        if self.error is not None:
            raise self.error


class Apps(list):
    active = property(lambda self: self[0] if self else None)


def excel(*fullnames: str, sheets: tuple[str, ...] = ("Sheet1",)) -> Any:
    """``xlwings`` with one running Excel that has these workbooks open."""
    app = App()
    app.books.extend(Book(app, name, sheets) for name in fullnames)
    return SimpleNamespace(apps=Apps([app]))
