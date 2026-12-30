"""MCP tools that work in the user's open Excel workbook.

The table is read from the workbook and the figures and tables go back into
it, where the ribbon buttons put them: under the data. The analysis is
``application.analysis`` and the writing is the ribbon's own writeback in
``main``, so the sheet ends up as if the user had clicked the button, with the
same fingerprint, source record and data for Export Image.

Excel is reached through xlwings (COM on Windows, Apple events on macOS). No
XSTARS window opens, no cell with content is overwritten, and the workbook is
neither saved nor closed. ``mcp_server.configure`` adds these tools.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import sys
from collections.abc import Iterator
from dataclasses import replace
from datetime import date, datetime, time
from importlib import import_module
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult

from . import api, mcp_server
from .mcp_server import Preset, _clean, _finding, _report, _tool

MAX_READ_CELLS = 5000
STATUS_LIMIT = 250  # Excel refuses longer status-bar text
_CALL_REJECTED = -2147418111  # RPC_E_CALL_REJECTED: Excel is in cell-edit mode or a dialog
_COM_ATTEMPTS = 200

BUSY = (
    "Excel did not take the request. A cell is probably being edited or a dialog is open: "
    "ask the user to press Esc in Excel, then try again."
)
NOT_ALLOWED = (
    "macOS does not let this app control Excel. Ask the user to turn on Microsoft Excel for it "
    "in System Settings > Privacy & Security > Automation, then try again."
)


def unavailable_reason() -> str:
    """Why the Excel tools cannot run on this computer, or "" when they can."""
    if sys.platform not in ("darwin", "win32"):
        return "the Excel tools need Excel for Windows or Mac"
    if importlib.util.find_spec("xlwings") is None:
        return 'the Excel tools need xlwings: pip install "xstars[mcp]"'
    return ""


# ---------------------------------------------------------------------------
# Talking to Excel
# ---------------------------------------------------------------------------


def _xlwings() -> Any:
    xw = import_module("xlwings")
    if sys.platform == "win32":
        # By default xlwings repeats a refused call for ever, so one cell left
        # in edit mode would hang the server.
        import_module("xlwings._xlwindows").N_COM_ATTEMPTS = _COM_ATTEMPTS
    return xw


def _host_message(exc: Exception) -> str | None:
    """Plain words for an error Excel, COM or macOS raised; None for any other."""
    kind = type(exc).__name__
    module = type(exc).__module__ or ""
    if kind == "ExcelBusyError" or getattr(exc, "hresult", None) == _CALL_REJECTED:
        return BUSY
    if module.startswith("appscript"):
        number = getattr(exc, "errornumber", None)
        if number == -1743:
            return NOT_ALLOWED
        if number == -1712:
            return BUSY
        return (f"Excel reported an error ({number}). If a cell is being edited or a dialog is "
                "open, ask the user to press Esc in Excel, then try again.")
    if kind == "com_error":
        return f"Excel reported an error: {exc}"
    if module.startswith("xlwings"):
        return f"Excel: {exc}"
    return None


@contextlib.contextmanager
def _excel_errors(prefix: str = "") -> Iterator[None]:
    try:
        yield
    except ToolError:
        raise
    except Exception as exc:
        message = _host_message(exc)
        if message is None and not prefix:
            raise
        raise ToolError(prefix + (message or f"{type(exc).__name__}: {exc}")) from exc


def _open_books(xw: Any) -> list[Any]:
    return [book for app in xw.apps for book in app.books]


def _active_book(xw: Any) -> Any:
    app = xw.apps.active if len(xw.apps) else None
    if app is None:
        raise ToolError("Excel is not running. Ask the user to open the workbook in Excel.")
    if not len(app.books):
        raise ToolError("No workbook is open in Excel. Ask the user to open it.")
    return app.books.active


def _find_book(xw: Any, workbook: str | None) -> tuple[Any, bool]:
    """The workbook asked for (default: the active one), and whether it is the active one."""
    active = _active_book(xw)
    if not workbook:
        return active, True
    wanted = workbook.strip()
    books = _open_books(xw)
    for book in books:
        if wanted in (book.name, book.fullname):
            return book, book.fullname == active.fullname
    names = ", ".join(repr(book.name) for book in books)
    raise ToolError(
        f"{workbook!r} is not open in Excel. Open workbooks: {names}. Ask the user to open it, "
        "or read the file without Excel through `analyze`."
    )


def _find_sheet(book: Any, sheet: str | None) -> Any:
    if not sheet:
        return book.sheets.active
    for item in book.sheets:
        if item.name == sheet:
            return item
    names = ", ".join(repr(item.name) for item in book.sheets)
    raise ToolError(f"No sheet {sheet!r} in {book.name}. Sheets: {names}.")


def _selection(book: Any) -> Any | None:
    """The selected range, or None when a picture or chart is selected."""
    selection = book.selection
    return selection if isinstance(getattr(selection, "row", None), int) else None


def _areas(rng: Any) -> int:
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            return int(rng.api.Areas.Count)
    return str(rng.address).count(",") + 1


def _a1(row: int, column: int) -> str:
    from .application.contracts import cell_to_a1

    return cell_to_a1(row, column)


def _address(rng: Any) -> str:
    return str(rng.address).replace("$", "")


def _named_range(sheet: Any, cell_range: str) -> Any:
    from . import verify

    box = verify._parse_range(cell_range)
    if box is None:
        raise ToolError(f"Range {cell_range!r} is not an A1 range like 'B2:E9'.")
    r0, c0, r1, c1 = box
    return sheet.range((r0 + 1, c0 + 1), (r1 + 1, c1 + 1))


def _within_used(sheet: Any, rng: Any) -> Any:
    """The part of *rng* inside the sheet's used area.

    Whole columns are often selected (A:D); that is a million rows.
    """
    used = sheet.used_range
    last, end = used.last_cell, rng.last_cell
    top, left = max(rng.row, used.row), max(rng.column, used.column)
    bottom, right = min(end.row, last.row), min(end.column, last.column)
    if bottom < top or right < left:
        raise ToolError(f"{sheet.name}!{_address(rng)} is empty.")
    if (top, left, bottom, right) == (rng.row, rng.column, end.row, end.column):
        return rng
    return sheet.range((top, left), (bottom, right))


def _table_range(xw: Any, workbook: str | None, sheet: str | None,
                 cell_range: str | None) -> tuple[Any, Any, Any]:
    """The workbook, sheet and range to analyse; without *cell_range*, the selection."""
    book, is_active = _find_book(xw, workbook)
    if cell_range:
        target = _find_sheet(book, sheet)
        return book, target, _within_used(target, _named_range(target, cell_range))
    if not is_active:
        raise ToolError(f"{book.name} is not the workbook in front, so its selection cannot be "
                        "used. Give cell_range.")
    rng = _selection(book)
    if rng is None:
        raise ToolError("No cells are selected in Excel (a picture or chart may be). Give "
                        "cell_range, or ask the user to select the table.")
    if sheet and rng.sheet.name != sheet:
        raise ToolError(f"The selection is on sheet {rng.sheet.name!r}, not {sheet!r}. "
                        "Give cell_range.")
    if _areas(rng) != 1:
        raise ToolError(f"The selection {_address(rng)} has several separate parts. Give one "
                        "cell_range with the header row and the values.")
    if rng.rows.count < 2:
        raise ToolError(f"Only {rng.sheet.name}!{_address(rng)} is selected. Give cell_range (see "
                        "excel_read), or ask the user to select the table with its header row.")
    return book, rng.sheet, _within_used(rng.sheet, rng)


def _values(rng: Any) -> list[list[Any]]:
    return [list(row) for row in rng.options(ndim=2).value]


def _plain_cell(value: Any) -> Any:
    """A cell as the analysis takes it: a date is text (a label), NaN is empty."""
    if isinstance(value, datetime):
        midnight = value.time() == time()
        return value.date().isoformat() if midnight else value.isoformat(sep=" ")
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


# ---------------------------------------------------------------------------
# Writing the results
# ---------------------------------------------------------------------------


def _last_column(sheet: Any) -> int:
    return int(sheet.cells.last_cell.column)


def _columns_covered(sheet: Any, row: int, column: int, width: float) -> int:
    """The last column a picture *width* points wide reaches from *column*."""
    right = float(sheet.range((row, column)).left) + width
    last, end = column, _last_column(sheet)
    while last < end and float(sheet.range((row, last + 1)).left) < right:
        last += 1
    return last


def _filled_cells(sheet: Any, row: int, first: int, last: int) -> list[tuple[int, int]]:
    """Cells with content (a formula counts) from *row* down, in columns *first* to *last*."""
    bottom = sheet.used_range.last_cell.row
    if bottom < row:
        return []
    content = sheet.range((row, first), (bottom, last)).formula
    if not isinstance(content, (list, tuple)):
        content = [[content]]
    elif content and not isinstance(content[0], (list, tuple)):
        content = [content] if row == bottom else [[cell] for cell in content]
    return [
        (row + r, first + c)
        for r, line in enumerate(content)
        for c, cell in enumerate(line)
        if cell not in (None, "")
    ]


def _require_free(sheet: Any, row: int, column: int, last_column: int) -> None:
    """Refuse unless everything from *row* down is free in the columns the results take.

    How far down the results reach depends on Excel's row heights, so the
    whole rest of those columns has to be free.
    """
    from . import main

    filled = _filled_cells(sheet, row, column, last_column)
    left = float(sheet.range((row, column)).left)
    edge = sheet.range((row, last_column))  # may be the sheet's last column
    right = float(edge.left) + float(edge.width)
    top = float(sheet.range((row, column)).top)
    drawings = []
    for item in [*sheet.pictures, *sheet.charts]:
        bottom = float(item.top) + float(item.height)
        if bottom > top and float(item.left) < right and float(item.left) + float(item.width) > left:
            drawings.append((item.name, bottom))
    if not filled and not drawings:
        return
    found = []
    if filled:
        found.append(f"{_a1(*filled[0])} has content")
    if drawings:
        found.append(f"the picture or chart {drawings[0][0]!r} is there")
    free = max([row, *(r + 2 for r, _ in filled)])
    if drawings:
        free = main._row_below(sheet, free, column, max(bottom for _, bottom in drawings) + 15)
    raise ToolError(
        f"Nothing was written: the results would go to {sheet.name}!{_a1(row, column)} and below, "
        f"and {' and '.join(found)}. XSTARS does not overwrite or cover anything. The first free "
        f"place below is output_cell '{_a1(free, column)}'; use it, or ask the user where the "
        "results should go."
    )


def _is_protected(sheet: Any) -> bool:
    with contextlib.suppress(Exception):
        if sys.platform == "win32":
            return bool(sheet.api.ProtectContents)
        return sheet.api.protect_contents.get() is True
    return False


def _unique_names(sheet: Any, book: Any, images: list[Any]) -> list[Any]:
    """*images* under names no picture on the sheet has, so none is replaced."""
    from . import main

    taken = {picture.name for picture in sheet.pictures}
    named = []
    for image in images:
        name = image.name
        if name.rpartition("_")[2].isdigit():
            name = main._next_plot_name(sheet, name.rpartition("_")[0], book=book)
        base, number = name, 2
        while name in taken:
            name = f"{base}_{number}"
            number += 1
        taken.add(name)
        named.append(replace(image, name=name))
    return named


def _register(book: Any, sheet: Any, host: Any, pictures: list[Any],
              standard: tuple[Any, Any] | None) -> None:
    """Keep each picture's data so Export Image can redraw it, as the ribbon does."""
    from . import artifacts, main
    from .application import analysis as engine

    images = host.writeback_plan.images
    if isinstance(host, engine.LabeledAnalysisResult):
        for target, image, picture in zip(host.target_results, images, pictures, strict=True):
            main._register_artifact_best_effort(
                book, sheet, picture, image.name, target.transformed_data,
                target.render_config, target.stats_result,
            )
        return
    for image, picture in zip(images, pictures, strict=True):
        if image.source_key == "standard_curve_figure" and standard is not None:
            payload, config = standard
            frame, conc, od = engine.prepare_elisa_standard(payload)
            main._register_artifact_best_effort(
                book, sheet, picture, image.name, frame, config,
                renderer_kind=artifacts.RendererKind.STANDARD_CURVE,
                renderer_params=artifacts.standard_curve_renderer_params(
                    conc, od, host.render_config.elisa_fit_result),
            )
            continue
        survival = getattr(host.stats_result, "test", None) in {
            "logrank", "gehan_breslow_wilcoxon",
        }
        main._register_artifact_best_effort(
            book, sheet, picture, image.name, host.transformed_data,
            host.extra_render_configs.get(image.source_key, host.render_config),
            None if survival else host.stats_result,
            renderer_kind=(
                artifacts.RendererKind.SURVIVAL if survival
                else artifacts.RendererKind.PLOT_ENGINE
            ),
        )


def _write(book: Any, sheet: Any, host: Any, standard: tuple[Any, Any] | None) -> list[str]:
    """Put the planned figures and tables on the sheet; return the picture names."""
    from . import main
    from .application.contracts import parse_cell

    plan = host.writeback_plan
    row, column = min(
        parse_cell(cell) for cell in
        [image.anchor_cell for image in plan.images] + [table.start_cell for table in plan.tables]
    )
    last = max([column, *(parse_cell(table.start_cell)[1] + len(table.values[0]) - 1
                          for table in plan.tables)])
    if last > _last_column(sheet):
        raise ToolError(f"Nothing was written: the tables do not fit to the right of "
                        f"{sheet.name}!{_a1(row, column)}. Use an output_cell further left.")
    for image in plan.images:
        width = image.width or host.figure_sources[image.source_key].get_size_inches()[0] * 72
        last = max(last, _columns_covered(sheet, row, column, float(width)))
    if _is_protected(sheet):
        raise ToolError(f"Nothing was written: sheet {sheet.name!r} is protected. Ask the user to "
                        "unprotect it, or to copy the table to another sheet.")
    _require_free(sheet, row, column, last)
    plan.images = _unique_names(sheet, book, plan.images)
    plan.status_message = plan.status_message[:STATUS_LIMIT]
    with _excel_errors(f"The results may be only partly written at {sheet.name}!"
                       f"{_a1(row, column)}; check the sheet before trying again. "):
        pictures = main._execute_analysis_writeback(book, sheet, host)
    _register(book, sheet, host, pictures, standard)
    return [picture.name for picture in pictures]


def _as_result(host: Any, preset: str, fingerprint: str, standard_curve: Any) -> api.Result:
    """The analysis that was written, in the shape `analyze` reports."""
    from .application import analysis as engine

    result = api.Result(preset=preset, fingerprint=fingerprint, analyses=[],
                        standard_curve=standard_curve)
    if isinstance(host, engine.LabeledAnalysisResult):
        result.labeled = True
        result.analyses = [
            api.Analysis(t.name, t.transformed_data, t.stats_result, t.render_config, t.figure)
            for t in host.target_results
        ]
        return result
    result.analyses = [
        api.Analysis("", host.transformed_data, host.stats_result, host.render_config, host.figure)
    ]
    result.dose_response = engine.dose_response_fit(host.preset, host.render_config)
    result.extra_figures.update(host.extra_figures)
    return result


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@_tool
def excel_workbooks() -> dict[str, Any]:
    """List the workbooks open in Excel, their sheets, and what the user has selected.

    `active` is the workbook in front, with its active sheet and `selection` (null when a picture
    or chart is selected). Reads names and addresses only, no cell values.
    """
    with _excel_errors():
        xw = _xlwings()
        active = _active_book(xw)
        selection = _selection(active)
        return _clean({
            "active": {
                "workbook": active.name,
                "sheet": active.sheets.active.name,
                "selection": None if selection is None else _address(selection),
            },
            "workbooks": [
                {"workbook": book.name, "sheets": [sheet.name for sheet in book.sheets]}
                for book in _open_books(xw)
            ],
        })


@_tool
def excel_read(
    workbook: str | None = None,
    sheet: str | None = None,
    cell_range: str | None = None,
) -> dict[str, Any]:
    """Read cells of an open workbook to see how the table is laid out. Changes nothing.

    Without `cell_range` it reads the user's selection, or the used area of the sheet when only
    one cell is selected or `sheet` is given. At most 5000 cells come back (`truncated` says so).
    `range` is the address of the rows returned; pass the table's own range to `excel_analyze`.
    """
    with _excel_errors():
        xw = _xlwings()
        book, is_active = _find_book(xw, workbook)
        target = _find_sheet(book, sheet)
        rng = None
        if cell_range:
            rng = _within_used(target, _named_range(target, cell_range))
        elif is_active and not sheet:
            selected = _selection(book)
            if selected is not None and selected.count > 1 and _areas(selected) == 1:
                target = selected.sheet
                rng = _within_used(target, selected)
        if rng is None:
            rng = target.used_range
        rows, columns = rng.rows.count, rng.columns.count
        shown_columns = min(columns, MAX_READ_CELLS)
        shown = min(rows, max(1, MAX_READ_CELLS // shown_columns))
        truncated = shown < rows or shown_columns < columns
        if truncated:
            rng = target.range((rng.row, rng.column),
                               (rng.row + shown - 1, rng.column + shown_columns - 1))
        return _clean({
            "workbook": book.name, "sheet": target.name, "range": _address(rng),
            "rows": [[_plain_cell(cell) for cell in row] for row in _values(rng)],
            "truncated": truncated,
        })


@_tool
def excel_analyze(
    preset: Preset = "none",
    workbook: str | None = None,
    sheet: str | None = None,
    cell_range: str | None = None,
    standards_range: str | None = None,
    settings: dict[str, Any] | None = None,
    output_cell: str | None = None,
    figure: bool = True,
) -> CallToolResult:
    """Analyse a table in the open Excel workbook and write the figure and results under it.

    Does what the XSTARS ribbon button does: reads the table (default: the user's selection; or
    `cell_range` with the header row, on `sheet` of `workbook`), runs the analysis, and puts the
    figure and the statistics tables on the same sheet two rows below the data, or at
    `output_cell` (A1, same sheet). `settings` takes the names listed by `list_presets`. ELISA
    also needs `standards_range` on the same sheet (concentrations as header, OD below).

    Cells with content are never overwritten: if the place is taken nothing is written and the
    error names a free cell. The workbook is not saved; tell the user where the results are and
    that saving is up to them. Returns what `analyze` returns, plus `written`. Every call adds a
    new figure and tables, so settle the settings first; use `redraw` to try out looks.
    """
    from .application import analysis as engine
    from .application.contracts import SelectionPayload, parse_cell
    from .provenance import source_location

    options = dict(settings or {})
    for name in mcp_server.SOURCE_OPTIONS:
        options.pop(name, None)
    if preset == "elisa" and not standards_range:
        raise ToolError("ELISA needs standards_range: the standards on the same sheet "
                        "(concentrations as the header row, OD below).")
    output = None
    if output_cell:
        try:
            output = parse_cell(output_cell.replace("$", "").strip().upper())
        except ValueError as exc:
            raise ToolError(f"output_cell {output_cell!r} is not a cell like 'A20'.") from exc

    with _excel_errors():
        from . import main

        book, target, rng = _table_range(_xlwings(), workbook, sheet, cell_range)
        workbook_name = main._saved_workbook_name(book)

        source = source_location(workbook_name, target.name, _address(rng))
        raw = _values(rng)
        rows = [[_plain_cell(cell) for cell in row] for row in raw]
        if len(rows) < 2 or not any(cell not in (None, "") for cell in rows[0]):
            raise ToolError(f"{target.name}!{_address(rng)} needs a header row of group names "
                            "and rows of values below it.")
        # From the cells as they are, dates included, like the ribbon.
        fingerprint = api._table_fingerprint(raw)
        bottom = rng.row + len(rows)
        standard = None
        fit = None
        if preset == "survival":
            config = api.make_settings(None, **options)
            config = replace(config, data_sha256=fingerprint, **source)
            start = _a1(*(output or (bottom + 2, rng.column)))
            host = engine.analyze_survival_rows(
                rows, config, output_start_cell=start,
            )
            pictures = _write(book, target, host, None)
            notes = [f"The results are in {book.name}, sheet {target.name}, from {start} down. "
                     "The workbook has not been saved."]
            if sys.platform == "darwin" and not workbook_name:
                notes.append("This workbook has never been saved, so the ribbon's Export Image cannot "
                             "redraw these figures. Save it before analysing to keep that.")
            return _report(
                _as_result(host, "survival", fingerprint, None), rows, options, source, figure=figure,
                extra={"written": {"workbook": book.name, "sheet": target.name, "start_cell": start,
                                   "pictures": pictures, "saved": False}},
                more_notes=notes,
            )
        config, labels, frame = api._resolve_settings(rows, preset, None, options)
        if preset == "elisa":
            area = _within_used(target, _named_range(target, str(standards_range)))
            samples, standards = (
                SelectionPayload(values, _address(cells), target.name, workbook=workbook_name)
                for values, cells in (
                    (rows, rng), ([[_plain_cell(c) for c in row] for row in _values(area)], area))
            )
            bottom = max(bottom, area.row + len(standards.values))
        start = _a1(*(output or (bottom + 2, rng.column)))

        host: Any
        if preset == "elisa":
            # Samples and standards each carry their own fingerprint and range.
            config = replace(config, data_sha256="")
            host = engine.elisa_selections(
                standards, samples, config, output_start_cell=start, show_fit_curve=True)
            fit = host.render_config.elisa_fit_result
            standard = (standards, engine.with_source(
                replace(config, elisa_fit_result=fit), standards))
        else:
            host = engine.analyze_table(
                labels, frame, replace(config, data_sha256=fingerprint, **source),
                output_start_cell=start, include_processed_data=preset != "none")

        pictures = _write(book, target, host, standard)
        notes = [f"The results are in {book.name}, sheet {target.name}, from {start} down. "
                 "The workbook has not been saved."]
        if sys.platform == "darwin" and not workbook_name:
            notes.append("This workbook has never been saved, so the ribbon's Export Image cannot "
                         "redraw these figures. Save it before analysing to keep that.")
        return _report(
            _as_result(host, preset, fingerprint, fit), rows, options, source, figure=figure,
            extra={"written": {"workbook": book.name, "sheet": target.name, "start_cell": start,
                               "pictures": pictures, "saved": False}},
            more_notes=notes,
        )


@_tool
def excel_data_check(
    workbook: str | None = None,
    sheet: str | None = None,
    cell_range: str | None = None,
) -> dict[str, Any]:
    """Look for groups or values entered twice in a table of the open workbook.

    Takes the table as `excel_analyze` does (default: the selection). Writes nothing to the
    workbook and runs no statistics. Findings are as in `data_check`.
    """
    with _excel_errors():
        book, target, rng = _table_range(_xlwings(), workbook, sheet, cell_range)
        rows = [[_plain_cell(cell) for cell in row] for row in _values(rng)]
        findings = [_finding(item) for item in api.data_check(rows)]
        return {"findings": findings, "count": len(findings),
                "workbook": book.name, "sheet": target.name, "range": _address(rng)}


READING_TOOLS = (excel_workbooks, excel_read, excel_data_check)
WRITING_TOOLS = (excel_analyze,)
