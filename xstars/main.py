"""Entry points for XSTARS, called via xlwings RunPython."""

# Excel/xlwings and tkinter expose host-specific dynamic APIs that lack complete stubs.
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false

from __future__ import annotations

import logging
import os
import re
import sys
import traceback
from contextlib import contextmanager, suppress
from dataclasses import replace
from importlib import import_module
from typing import Any, cast

import pandas as pd

from . import artifacts, integrity
from .annotations import layout_notice
from .config import ExperimentPreset, PrismConfig
from .error_log import log_error
from .last_run import clear_last_run, quick_run_config, quick_status, repeats_grouped_chart
from .data_handler import DataHandler
from .data_type import frame_looks_ordinal
from .fingerprint import data_fingerprint
from .plot_engine import PlotEngine, canvas_export_options, export_figure
from .provenance import SOURCE_KEYS, set_source_workbook, source_location
from .stats_engine import StatsEngine

try:
    from .ui_dialog import SettingsDialog, SelectionSummary, TransformOnlyDialog
except ModuleNotFoundError as _exc:
    # A Python without tkinter (Homebrew's, for one) opens no windows. The
    # MCP server's Excel tools use this module and need none.
    if "tkinter" not in str(_exc):
        raise
    _NO_WINDOWS = f"XSTARS windows need tkinter, which this Python does not have ({_exc})."

    def _no_window(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(_NO_WINDOWS)

    SettingsDialog = SelectionSummary = TransformOnlyDialog = cast(Any, _no_window)

xw = import_module("xlwings")
_application_analysis = import_module(".application.analysis", __package__)

try:
    _ttkb = import_module("ttkbootstrap")
    HAS_TTKB = True
except ImportError:
    _ttkb = None
    HAS_TTKB = False

_ARTIFACT_LOGGER = logging.getLogger(f"{__name__}.artifacts")
_LAST_ARTIFACT_DIAGNOSTIC: str | None = None
_LAST_ARTIFACT_DISCOVERY_ERRORS: list[artifacts.ArtifactError] = []
_UNSAVED_WORKBOOK_ARTIFACT_MESSAGE = (
    "This workbook has not been saved. Save the workbook, then regenerate "
    "the chart to enable macOS export."
)


class _UnsavedWorkbookError(artifacts.ArtifactIdentityError):
    """The workbook has no saved path, so charts cannot be registered yet."""


def get_last_artifact_diagnostic() -> str | None:
    """Return the last non-blocking artifact registration failure, if any."""
    return _LAST_ARTIFACT_DIAGNOSTIC


def _workbook_artifact_identifier(book: Any) -> str:
    """Return a Save-As-sensitive path identity or fail closed if unsaved."""
    # xlwings Book has no ``path`` attribute (at least since 0.33/0.37), so the
    # saved/unsaved gate must not depend on it: derive the directory from the
    # workbook fullname instead. An unsaved workbook reports a bare name such
    # as "Book1" with no directory component.
    fullname = getattr(book, "fullname", None)
    if (
        isinstance(fullname, str)
        and fullname.strip()
        and os.path.dirname(fullname.strip()) != ""
    ):
        return f"path:{os.path.abspath(os.path.expanduser(fullname.strip()))}"
    raise _UnsavedWorkbookError(_UNSAVED_WORKBOOK_ARTIFACT_MESSAGE)


def _saved_workbook_name(book: Any) -> str:
    """The workbook's file name, or "" while it has never been saved.

    An unsaved workbook is called "Book1" by Excel, which names no file, so
    it is left out of a figure's source record.
    """
    fullname = getattr(book, "fullname", None)
    if not isinstance(fullname, str):
        return ""
    folder, _, name = fullname.strip().replace("\\", "/").rpartition("/")
    return name if folder else ""


def _selection_source(sel: Any) -> dict[str, str]:
    """Workbook file name, sheet and A1 range of *sel*; blanks where unknown."""
    try:
        sheet = sel.sheet
        return source_location(
            _saved_workbook_name(getattr(sheet, "book", None)), sheet.name, sel.address
        )
    except Exception:  # noqa: BLE001 - a figure without a source record is fine
        _ARTIFACT_LOGGER.debug("No source location for the selection", exc_info=True)
        return source_location()


def _set_source(config: PrismConfig, source: Any) -> None:
    """Record where the analyzed table was selected (see ``_selection_source``)."""
    if not isinstance(source, dict):
        source = _selection_source(source)
    for key in SOURCE_KEYS:
        setattr(config, key, str(source.get(key, "") or ""))


def _refresh_source_workbook(fig: Any, book: Any) -> None:
    """Give an exported figure the workbook's current file name.

    The figure's record was made when the chart was drawn; the workbook may
    have been saved or renamed since.
    """
    try:
        set_source_workbook(fig, _saved_workbook_name(book))
    except Exception:  # noqa: BLE001 - export must not fail over the record
        _ARTIFACT_LOGGER.debug("Source workbook name not refreshed", exc_info=True)


def _register_artifact_best_effort(
    book: Any,
    sheet,
    picture,
    requested_name: str,
    dataframe: pd.DataFrame,
    config: PrismConfig,
    stats_result=None,
    *,
    renderer_kind: artifacts.RendererKind = artifacts.RendererKind.PLOT_ENGINE,
    renderer_params: dict | None = None,
) -> bool:
    """Register one inserted picture without ever blocking the generation flow.

    The payload is stored under the workbook path, sheet and picture name
    (saved workbooks; what macOS export uses). On Windows it is also stored
    under a random tag written into the picture itself, so Export finds it
    whether or not the workbook was saved when the chart was drawn.
    """
    global _LAST_ARTIFACT_DIAGNOSTIC
    tagged = False
    try:
        if sys.platform == "win32":
            tagged = _tag_picture_with_payload(
                picture,
                dataframe,
                config,
                stats_result,
                renderer_kind=renderer_kind,
                renderer_params=renderer_params,
            )
        sheet_name = getattr(sheet, "name", None)
        if not isinstance(sheet_name, str) or not sheet_name.strip():
            raise ValueError(
                "Worksheet identity is unavailable for artifact registration"
            )
        actual_name = getattr(picture, "name", None)
        if not isinstance(actual_name, str) or not actual_name.strip():
            actual_name = requested_name
        identity = artifacts.ArtifactIdentity(
            workbook=_workbook_artifact_identifier(book),
            sheet=sheet_name,
            picture=actual_name,
        )
        payload = artifacts.build_payload(
            identity,
            dataframe,
            config,
            stats_result,
            renderer_kind=renderer_kind,
            renderer_params=renderer_params,
        )
        artifacts.save_artifact(payload)
    except _UnsavedWorkbookError as exc:
        if tagged:  # Windows export uses the tag; nothing is missing
            _LAST_ARTIFACT_DIAGNOSTIC = None
            return True
        _LAST_ARTIFACT_DIAGNOSTIC = f"{type(exc).__name__}: {exc}"
        # An unsaved workbook is a normal state, not a failure. Log it below
        # WARNING: xlwings on macOS shows any stderr output as an Error box,
        # and Export already tells the user to save and regenerate.
        _ARTIFACT_LOGGER.info(
            "Chart inserted, but rebuild artifact registration failed: %s",
            _LAST_ARTIFACT_DIAGNOSTIC,
        )
        return False
    except Exception as exc:
        _LAST_ARTIFACT_DIAGNOSTIC = f"{type(exc).__name__}: {exc}"
        _ARTIFACT_LOGGER.warning(
            "Chart inserted, but rebuild artifact registration failed: %s",
            _LAST_ARTIFACT_DIAGNOSTIC,
        )
        return tagged
    _LAST_ARTIFACT_DIAGNOSTIC = None
    return True


# Windows: each XSTARS picture carries a random tag in its Title (kept in the
# .xlsx, not shown in Excel's Alt Text pane) that names its rebuild payload.
# The tag is unique per inserted picture, so a payload can never be applied
# to another chart, and it survives Save, Save As, a sheet rename and copying
# the picture: a copy is the same chart.
_REBUILD_TAG_PREFIX = "xstars-rebuild:"
_REBUILD_TAG_SCOPE = "picture-tag"
_REBUILD_TAG_RE = re.compile(r"^xstars-rebuild:([0-9a-f]{32})$")


def _tag_identity(token: str) -> artifacts.ArtifactIdentity:
    return artifacts.ArtifactIdentity(
        workbook=_REBUILD_TAG_SCOPE, sheet=_REBUILD_TAG_SCOPE, picture=token
    )


def _tag_picture_with_payload(
    picture,
    dataframe: pd.DataFrame,
    config: PrismConfig,
    stats_result=None,
    *,
    renderer_kind: artifacts.RendererKind = artifacts.RendererKind.PLOT_ENGINE,
    renderer_params: dict | None = None,
) -> bool:
    """Store a payload under a new tag and write the tag into *picture* (Windows)."""
    import uuid

    token = uuid.uuid4().hex
    try:
        # xlwings' picture.api is Excel's legacy Picture; Title is on its shape.
        shape_range = picture.api.ShapeRange
    except Exception as exc:
        _ARTIFACT_LOGGER.warning("Could not tag the chart for export: %s", exc)
        return False
    try:
        payload = artifacts.build_payload(
            _tag_identity(token),
            dataframe,
            config,
            stats_result,
            renderer_kind=renderer_kind,
            renderer_params=renderer_params,
        )
        artifacts.save_artifact(payload)
        shape_range.Title = f"{_REBUILD_TAG_PREFIX}{token}"
    except Exception as exc:
        _ARTIFACT_LOGGER.warning("Could not tag the chart for export: %s", exc)
        with suppress(Exception):
            artifacts.invalidate_artifact(_tag_identity(token))
        return False
    return True


def _picture_tag_identity(shape) -> artifacts.ArtifactIdentity | None:
    """The tag identity written into a COM shape's Title, if any."""
    try:
        title = shape.Title
    except Exception:
        return None
    match = _REBUILD_TAG_RE.match(title.strip()) if isinstance(title, str) else None
    return _tag_identity(match.group(1)) if match else None


def _write_transformed_data(
    sheet, row: int, col: int, df: pd.DataFrame, title: str = "Processed Data"
) -> int:
    """Write transformed DataFrame to Excel. Returns next available row."""
    dest = sheet.range((row, col))
    dest.value = [[title]]
    row += 1
    dest = sheet.range((row, col))
    dest.value = [df.columns.tolist()] + df.values.tolist()
    row += len(df) + 2
    return row


def _next_plot_name(
    sheet, base: str = "XSTARS_Plot", *, book: Any | None = None
) -> str:
    """Return a name unused by pictures or a valid persisted artifact."""
    existing = {p.name for p in sheet.pictures}
    workbook_identifier: str | None = None
    raw_sheet_name = getattr(sheet, "name", None)
    sheet_name = (
        raw_sheet_name.strip()
        if isinstance(raw_sheet_name, str) and raw_sheet_name.strip()
        else None
    )
    if sys.platform == "darwin" and book is not None and sheet_name is not None:
        # Unsaved workbooks do not register artifacts, so only Excel names can
        # reserve a candidate. Non-Darwin name allocation remains unchanged.
        with suppress(artifacts.ArtifactIdentityError):
            workbook_identifier = _workbook_artifact_identifier(book)
    i = 1
    while True:
        name = f"{base}_{i}"
        if name not in existing:
            if workbook_identifier is None or sheet_name is None:
                return name
            identity = artifacts.ArtifactIdentity(
                workbook=workbook_identifier, sheet=sheet_name, picture=name
            )
            if not artifacts.has_artifact(identity):
                return name
        i += 1


def _labeled_picture_target(book: Any, sheet, fixed_name: str) -> tuple[str, bool]:
    """Choose a labeled-picture name without exposing stale Darwin payloads."""
    if sys.platform != "darwin":
        return fixed_name, True

    try:
        sheet_name = getattr(sheet, "name", None)
        if not isinstance(sheet_name, str) or not sheet_name.strip():
            raise artifacts.ArtifactIdentityError(
                "Worksheet identity is unavailable for artifact invalidation"
            )
        try:
            workbook_identifier = _workbook_artifact_identifier(book)
        except _UnsavedWorkbookError:
            # Unsaved workbooks never register artifacts, so no stale payload
            # can exist: replace the fixed-name picture as on other platforms.
            return fixed_name, True
        identity = artifacts.ArtifactIdentity(
            workbook=workbook_identifier,
            sheet=sheet_name.strip(),
            picture=fixed_name,
        )
        # Invalidate before Excel replaces the fixed-name picture. If this
        # fails, use a fresh identity so the new picture cannot load stale data.
        artifacts.invalidate_artifact(identity)
    except (artifacts.ArtifactError, OSError, ValueError) as exc:
        _ARTIFACT_LOGGER.warning(
            "Could not safely reuse labeled chart identity %s; using a new name: %s",
            fixed_name,
            exc,
        )
        return _next_plot_name(sheet, fixed_name, book=book), False
    return fixed_name, True


def _selection_output_row(selection, data_rows: int) -> int:
    """Return the legacy output row, tolerating incomplete xlwings mocks."""
    row_count = selection.rows.count
    if not isinstance(row_count, int):
        row_count = data_rows + 1  # header plus data rows
    return selection.row + row_count + 2


# Space between a picture and what follows it, in points.
_PICTURE_GAP_PT = 15


def _row_below(sheet, row: int, column: int, bottom: float) -> int:
    """The first row at or after *row* that starts at or below *bottom* (points)."""
    for candidate in range(row, row + 1000):
        top = sheet.range((candidate, column)).top
        if not isinstance(top, (int, float)) or top >= bottom:
            return candidate
    return row + 1000


def _row_after_picture(sheet, row: int, column: int, picture) -> int:
    """The row where content can start under *picture*."""
    try:
        bottom = float(picture.top) + float(picture.height) + _PICTURE_GAP_PT
    except (AttributeError, TypeError, ValueError):
        return row
    return _row_below(sheet, row, column, bottom)


def _execute_analysis_writeback(book, sheet, result) -> list:
    """Execute a host-neutral WritebackPlan through the Excel adapter.

    Items go down the sheet in planned order. When a picture covers more
    rows than the plan reserved (``rows``), everything planned below it
    moves down by the difference.

    Returns the pictures inserted for writeback-plan images, in plan order,
    so callers can register rebuild payloads against the actual Excel-assigned
    picture names.
    """
    plan = result.writeback_plan
    items = sorted(
        [(_application_analysis.parse_cell(i.anchor_cell)[0], 0, n, i)
         for n, i in enumerate(plan.images)]
        + [(_application_analysis.parse_cell(t.start_cell)[0], 1, n, t)
           for n, t in enumerate(plan.tables)],
        key=lambda item: item[:3],
    )
    inserted_pictures: list = []
    shift = 0
    for planned_row, is_table, _order, item in items:
        row = planned_row + shift
        if is_table:
            column = _application_analysis.parse_cell(item.start_cell)[1]
            sheet.range((row, column)).value = item.values
            continue
        image = item
        column = _application_analysis.parse_cell(image.anchor_cell)[1]
        source = (
            image.artifact.path
            if image.artifact is not None
            else result.figure_sources[image.source_key]
        )
        top = sheet.range((row, column)).top
        if inserted_pictures and image.rows is None:
            # Rows may be shorter than the plan assumed; never cover a picture.
            previous = inserted_pictures[-1]
            top = max(top, previous.top + previous.height + _PICTURE_GAP_PT)
        kwargs = {
            "name": image.name,
            "left": sheet.range((row, column)).left,
            "top": top,
        }
        if image.artifact is None:
            kwargs["export_options"] = canvas_export_options(source)
        if image.width is not None:
            kwargs["width"] = image.width
        if image.height is not None:
            kwargs["height"] = image.height
        picture = sheet.pictures.add(source, **kwargs)
        inserted_pictures.append(picture)
        if image.rows is not None:
            needed = _row_after_picture(sheet, row, column, picture) - row
            shift += max(0, needed - image.rows)

    book.app.status_bar = plan.status_message
    return inserted_pictures


def _register_writeback_artifacts(
    book, sheet, result, inserted_pictures, config
) -> None:
    """Best-effort rebuild-payload registration for pictures inserted by a WritebackPlan."""
    # Best-effort by contract: a length mismatch must skip stray registration
    # instead of crashing the chart flow, hence explicit strict=False.
    for image, picture in zip(
        result.writeback_plan.images, inserted_pictures, strict=False
    ):
        _register_artifact_best_effort(
            book,
            sheet,
            picture,
            image.name,
            result.transformed_data,
            result.extra_render_configs.get(image.source_key, config),
            result.stats_result,
        )


def _guess_control(groups: list[str]) -> str:
    """Pick the most likely control group from column names."""
    return _application_analysis.guess_control(groups)


def _guess_blank(groups: list[str]) -> str:
    """Pick the most likely blank group, or empty string if none found."""
    return _application_analysis.guess_blank(groups)


def _build_preset_options(config: PrismConfig):
    """Map flat PrismConfig fields to the appropriate preset Options dataclass."""
    return _application_analysis.build_preset_options(config)


def _apply_preset(df_wide, config: PrismConfig):
    """Apply experiment preset transform if configured. Returns transformed df."""
    return _application_analysis.apply_preset(df_wide, config)[0]


def _friendly_message(message: str) -> str:
    """Translate raw Python/library error messages into user-friendly hints."""
    # Mapping: (substring in raw message) → friendly message
    _PATTERNS: list[tuple[str, str | None]] = [
        (
            "arg must be a list, tuple, 1-d array, or Series",
            "Please select a valid data range.\n\n"
            "Requirements:\n"
            "• First row should be group names (header)\n"
            "• Rows below should contain numeric data\n"
            "• Select at least 2 columns (2 groups)",
        ),
        (
            "DataFrame constructor not properly called",
            "Please select a valid data range.\n\n"
            "The current selection could not be read as data.\n"
            "Make sure:\n"
            "• First row contains group names (header)\n"
            "• Rows below contain numeric data",
        ),
        (
            "No objects to concatenate",
            "No valid data detected in the selection.\n"
            "Please check that the selected range contains numeric values.",
        ),
        (
            "Need at least",
            None,  # keep original — already user-friendly from our own validate()
        ),
        (
            "Control group mean is zero",
            "Control group mean is zero — cannot normalize.\n"
            "Please check your control group data.",
        ),
    ]
    for pattern, friendly in _PATTERNS:
        if pattern in message:
            return friendly if friendly is not None else message
    return message


def _show_error(book: Any, message: str, *, is_unexpected: bool = False,
                parent_root=None) -> None:
    """Display a user-friendly error message via a Tkinter popup and Excel status bar."""
    friendly = _friendly_message(message)
    if is_unexpected:
        # For unexpected errors, show a generic hint + original for debugging
        friendly = (
            "Something went wrong. Please check your data selection.\n\n"
            "Requirements:\n"
            "• First row should be group names (header)\n"
            "• Rows below should contain numeric data\n"
            "• Select at least 2 columns (2 groups)\n\n"
            f"Details: {message[:300]}"
        )
    log_error("Excel", message)
    _set_status_bar_safely(book, f"XSTARS Error: {message}")
    root = None
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = parent_root if parent_root is not None else tk.Tk()
        if parent_root is None:
            root.withdraw()
            # Only change window hints on the root owned by this helper.
            try:
                root.attributes("-topmost", True)
            except Exception as exc:
                _ARTIFACT_LOGGER.debug("Tk topmost hint unavailable: %s", exc)
        messagebox.showerror("XSTARS", friendly, parent=root)
    except Exception:
        # Last resort: try VBA MsgBox
        try:
            book.app.macro("MsgBox")(
                f"XSTARS Error\n\n{friendly}",
                16,  # vbCritical
                "XSTARS",
            )
        except Exception as exc:
            _ARTIFACT_LOGGER.debug("VBA MsgBox fallback failed: %s", exc)
    finally:
        if root is not None and parent_root is None:
            try:
                root.destroy()
            except Exception as exc:
                _ARTIFACT_LOGGER.debug("Tk error window cleanup failed: %s", exc)


def _set_status_bar_safely(book: Any, text: str) -> None:
    """Show one short line in the status bar; never let it break an error report.

    Excel refuses status-bar text longer than 255 characters (a traceback, for
    example) with a COM error, which used to escape the error handler and end
    in the frozen app's "Unhandled exception in script" box.
    """
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    line = lines[0] if lines else "XSTARS"
    if len(line) > 250:
        line = line[:247] + "..."
    try:
        book.app.status_bar = line
    except Exception as exc:
        _ARTIFACT_LOGGER.debug("Status bar unavailable: %s", exc)


_USER_ERRORS = (ValueError, TypeError, KeyError)


def run() -> None:
    """Full flow: read selection → settings dialog → stats → plot → insert."""
    book = xw.Book.caller()
    try:
        _run_impl(book)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_quick() -> None:
    """Quick flow: read selection → default settings → stats → plot → insert."""
    book = xw.Book.caller()
    try:
        _run_quick_impl(book)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_wb() -> None:
    """Western Blot preset: read selection → WB normalization → dialog → stats → plot."""
    book = xw.Book.caller()
    try:
        _run_preset_impl(book, ExperimentPreset.WB)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_qpcr() -> None:
    """qPCR preset: read selection → ΔΔCt calculation → dialog → stats → plot."""
    book = xw.Book.caller()
    try:
        _run_preset_impl(book, ExperimentPreset.QPCR)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_cck8() -> None:
    """CCK-8 preset: read selection → viability % + IC50 → dialog → stats → plot."""
    book = xw.Book.caller()
    try:
        _run_preset_impl(book, ExperimentPreset.CCK8)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_ldh() -> None:
    """LDH preset (1.8): read selection → cytotoxicity % → dialog → stats → plot."""
    book = xw.Book.caller()
    try:
        _run_preset_impl(book, ExperimentPreset.LDH)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_luciferase() -> None:
    """Dual luciferase preset (1.8): firefly / Renilla → relative to control."""
    book = xw.Book.caller()
    try:
        _run_preset_impl(book, ExperimentPreset.LUCIFERASE)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_migration() -> None:
    """Migration / invasion / colony preset (1.8): counts, % of control or wound closure."""
    book = xw.Book.caller()
    try:
        _run_preset_impl(book, ExperimentPreset.MIGRATION)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_survival() -> None:
    """Survival: read a long or Prism table → dialog → Kaplan–Meier → plot."""
    book = xw.Book.caller()
    try:
        _run_survival_impl(book)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_superplot() -> None:
    """IF / IHC SuperPlot: n is biological replicates."""
    book = xw.Book.caller()
    try:
        _run_preset_impl(book, ExperimentPreset.SUPERPLOT)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def _range_rows(selection: Any) -> list[list[Any]]:
    """The selected cells as rows, header first."""
    value = selection.value
    if value is None:
        return []
    if not isinstance(value, list):
        return [[value]]
    if value and not isinstance(value[0], (list, tuple)):
        rows = getattr(getattr(selection, "rows", None), "count", 1)
        columns = getattr(getattr(selection, "columns", None), "count", 1)
        if rows == 1:
            return [list(value)]
        if columns == 1:
            return [[cell] for cell in value]
        return [list(value)]
    return [list(row) for row in value]


def _run_survival_impl(book: Any) -> None:
    """Read the selection as a survival table, open the dialog, write the figure."""
    from .fingerprint import data_fingerprint
    from .survival_dialog import SurvivalDialog

    raw_frames: dict[int, pd.DataFrame] = {}
    sel = _read_valid_selection(book)
    if sel is None:
        sel = _prompt_data_range(
            book, book.sheets.active, "XSTARS Survival",
            "Select a survival table with headers (Time/Event/Group or a Prism survival table):",
            raw_frames=raw_frames,
        )
    if sel is None:
        return
    # The macOS prompt also returns a pandas frame. Survival must keep the
    # sheet headers and cell values, including blank or duplicate Prism names.
    raw_frames.pop(id(sel), None)
    rows = _range_rows(sel)
    config = PrismConfig.load()
    dialog = SurvivalDialog(
        rows, base_config=config,
        selection_label=f"{sel.sheet.name}!{sel.address}",
    )
    chosen = dialog.show()
    if chosen is None:
        return
    try:
        chosen.data_sha256 = data_fingerprint(rows)
    except ValueError:
        chosen.data_sha256 = ""
    _set_source(chosen, sel)
    result = _application_analysis.analyze_survival_rows(
        rows,
        chosen,
        output_start_cell=_application_analysis.cell_to_a1(
            _selection_output_row(sel, max(len(rows) - 1, 0)), sel.column
        ),
        image_name=_next_plot_name(sel.sheet, book=book),
    )
    inserted = _execute_analysis_writeback(book, sel.sheet, result)
    _register_survival_artifacts(book, sel.sheet, result, inserted)


def _register_survival_artifacts(book, sheet, result, inserted_pictures) -> None:
    """Keep the survival table so Export Image can redraw the Kaplan–Meier figure."""
    for image, picture in zip(result.writeback_plan.images, inserted_pictures, strict=False):
        _register_artifact_best_effort(
            book, sheet, picture, image.name, result.transformed_data, result.render_config,
            renderer_kind=artifacts.RendererKind.SURVIVAL,
        )


def run_elisa() -> None:
    """ELISA preset: standard curve → back-calculate → stats → plot."""
    book = xw.Book.caller()
    try:
        _run_elisa_impl(book)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def _entry_selection_or_error(book: Any):
    """Return ``book.selection``, or ``None`` after a friendly error.

    Clicking a picture in Excel for Mac makes ``book.selection`` return
    ``None``; Run-style entries need a data range, so fail with a clear
    message instead of an ``AttributeError`` traceback (DC2 finding B-3's
    sibling case on the Run side, residual R1).
    """
    sel = getattr(book, "selection", None)
    if sys.platform == "darwin" and sel is None:
        _show_error(
            book,
            "Please select a data range on a worksheet first (a picture or "
            "chart appears to be selected).",
        )
        return None
    return sel


def _write_stats_summary(sheet: Any, row: int, col: int, stats_result: Any) -> int:
    """Write the test summary below a comparisons table; return the next row."""
    rows = [list(item) for item in getattr(stats_result, "summary", [])]
    if not rows:
        return row
    sheet.range((row, col)).value = rows
    return row + len(rows) + 1


def _run_elisa_impl(book: Any) -> None:
    """ELISA flow: read std curve selection → fit → dialog → select samples → back-calc → stats → plot."""
    from .presets.elisa_dialog import ELISADialog
    from .tools.standard_curve import back_calculate_frame, wide_to_conc_od

    raw_frames: dict[int, pd.DataFrame] = {}
    sel = _read_valid_selection(book)
    if sel is None:
        sel = _prompt_data_range(book, book.sheets.active, "XSTARS ELISA — Standards",
                                 "Select standard data (first row concentration headers):",
                                 raw_frames=raw_frames)
    if sel is None:
        return
    sheet = sel.sheet
    handler = DataHandler()

    # 1. Read current selection as standard curve data (columns = concentrations)
    raw = raw_frames.pop(id(sel), None)
    if raw is None:
        raw = cast(pd.DataFrame, sel.options(pd.DataFrame, header=1, index=False).value)
    handler.data_sha256 = _frame_fingerprint(raw)
    raw.columns = [str(c).strip() for c in raw.columns]
    handler._selection_ref = sel

    if raw.shape[1] < 2:
        raise ValueError(
            "Please select at least 2 columns of standard data.\n"
            "Column headers should be concentration values (e.g. 0, 15.6, 31.2, ...)."
        )

    df_std = raw.copy()
    for col in df_std.columns:
        df_std[col] = pd.to_numeric(df_std[col], errors="coerce")
    df_std = df_std.dropna(how="all").reset_index(drop=True)

    conc, od = wide_to_conc_od(df_std)
    if len(conc) < 2:
        raise ValueError(
            "Need at least 2 valid data points for standard curve fitting."
        )

    # 2. Show ELISA dialog (fit + chart/theme/output settings in one window)
    dialog = ELISADialog(conc, od)
    dlg_result = dialog.show()
    if dlg_result is None or dlg_result.fit_result is None:
        return

    fit = dlg_result.fit_result
    config = dlg_result.config or PrismConfig.load()
    config.experiment_preset = ExperimentPreset.ELISA
    config.elisa_fit_result = fit

    # 3. Select sample data via InputBox
    sample_df = _select_sample_data(book, sheet)
    if sample_df is None:
        return
    config.data_sha256 = str(sample_df.attrs.get(_FINGERPRINT_ATTR, ""))
    _set_source(config, sample_df.attrs.get(_SOURCE_ATTR) or source_location())

    # 4. Back-calculate: sample OD → concentration within the standards
    calculation = back_calculate_frame(fit, sample_df)
    conc_df = calculation.values

    # 5. Stats + plot
    try:
        handler.validate(conc_df)
    except ValueError as exc:
        if not calculation.outside:
            raise
        raise ValueError(f"{exc} {calculation.note().capitalize()}.") from exc

    engine = StatsEngine(config)
    stats_result = engine.analyze(conc_df)

    plotter = PlotEngine(config)
    fig = plotter.plot(conc_df, stats_result)

    if config.export_path:
        export_figure(fig, config.export_path, config.export_dpi)

    # 6. Under the selection: the figures, then the tables
    out_row = sel.row + sel.rows.count + 2
    out_col = sel.column

    pic_name = _next_plot_name(sheet, book=book)
    pic = sheet.pictures.add(
        fig,
        name=pic_name,
        left=sheet.range((out_row, out_col)).left,
        top=sheet.range((out_row, out_col)).top,
        export_options=canvas_export_options(fig),
    )
    _register_artifact_best_effort(
        book, sheet, pic, pic_name, conc_df, config, stats_result
    )
    out_row = _row_after_picture(sheet, out_row, out_col, pic)

    # Optional standard curve chart below the analysis chart
    if dlg_result.show_fit_curve:
        renderer_params = artifacts.standard_curve_renderer_params(conc, od, fit)
        # The curve is drawn from the standards table, so it carries that
        # table's fingerprint and location, not the samples'.
        std_config = replace(config, data_sha256=handler.data_sha256)
        _set_source(std_config, sel)
        fig_std = artifacts.build_standard_curve_figure(
            conc, od, renderer_params["fit"], std_config
        )
        std_name = _next_plot_name(sheet, "XSTARS_ELISA_StdCurve", book=book)
        std_pic = sheet.pictures.add(
            fig_std,
            export_options=canvas_export_options(fig_std),
            name=std_name,
            left=sheet.range((out_row, out_col)).left,
            top=sheet.range((out_row, out_col)).top,
        )
        _register_artifact_best_effort(
            book,
            sheet,
            std_pic,
            std_name,
            df_std,
            std_config,
            renderer_kind=artifacts.RendererKind.STANDARD_CURVE,
            renderer_params=renderer_params,
        )
        out_row = _row_after_picture(sheet, out_row, out_col, std_pic)

    # Standard curve parameters
    sheet.range((out_row, out_col)).value = "Standard Curve Results"
    out_row += 1
    param_data = [
        ["Method", fit.method],
        ["Equation", fit.equation_str],
        ["R²", fit.r_squared if fit.r_squared is not None else "N/A"],
    ]
    for k, v in fit.params.items():
        param_data.append([k, v])
    param_data += calculation.range_rows()
    sheet.range((out_row, out_col)).value = param_data
    out_row += len(param_data) + 1

    # Concentration data
    if config.output_data:
        out_row = _write_transformed_data(
            sheet, out_row, out_col, calculation.shown, "Back-Calculated Concentrations"
        )

    # Stats table
    if config.output_stats:
        stats_df = stats_result.to_dataframe()
        dest = sheet.range((out_row, out_col))
        dest.value = [stats_df.columns.tolist()] + stats_df.values.tolist()
        out_row += len(stats_df) + 2
        out_row = _write_stats_summary(sheet, out_row, out_col, stats_result)

    r2_str = f", R²={fit.r_squared:.4f}" if fit.r_squared else ""
    book.app.status_bar = (
        f"XSTARS: ELISA ({fit.method}{r2_str}) — {stats_result.decision_path}"
        + (f" | {calculation.note()}" if calculation.note() else "")
        + (f" | {layout_notice(fig)}" if layout_notice(fig) else "")
    )


_FINGERPRINT_ATTR = "xstars_data_sha256"
_SOURCE_ATTR = "xstars_data_source"


def _frame_fingerprint(raw: pd.DataFrame) -> str:
    """The data fingerprint of a range read with ``header=1``, or "" if none.

    Uses the frame already read, so Excel is not asked twice. An empty header
    cell may already be the text "None"; it counts as empty. The result
    matches the fingerprint XLUMEN computed for the table it copied (see
    ``xstars.fingerprint``).
    """
    try:
        header = [None if str(name) == "None" else name for name in raw.columns]
        rows = [list(row) for row in raw.itertuples(index=False, name=None)]
        return data_fingerprint([header, *rows])
    except Exception:  # noqa: BLE001 - a figure without a fingerprint is fine
        _ARTIFACT_LOGGER.debug("No data fingerprint for the selection", exc_info=True)
        return ""


def _looks_like_superplot_rows(rows: list[list[Any]], config: PrismConfig) -> bool:
    from .superplot import looks_like_superplot_selection

    try:
        return looks_like_superplot_selection(rows, config)
    except ValueError:
        return False


def _superplot_summary(handler: DataHandler, sel, raw: pd.DataFrame,
                       rows: list[list[Any]], config: PrismConfig) -> SelectionSummary:
    from .superplot import dialog_preview

    handler.data_sha256 = _frame_fingerprint(raw)
    handler._selection_ref = sel
    handler.used_superplot_summary = True
    groups, sizes, nested, layout, _parsed = dialog_preview(rows, config)
    # Keep a placeholder only for the settings payload shape. After OK, a
    # non-SuperPlot preset rebuilds the real selection from raw_rows.
    frame = pd.DataFrame({group: [0.0] for group in groups})
    payload = (None, frame, sel.sheet, sel, handler.data_sha256)
    names = [str(cell).strip() if cell is not None else "" for cell in rows[0]]
    return SelectionSummary(
        groups,
        sizes,
        f"{sel.sheet.name}!{sel.address}",
        False,
        payload,
        raw_rows=rows,
        nested_suggested=nested,
        column_names=names,
        table_layout=layout,
    )


def _standard_from_rows(handler: DataHandler, rows: list[list[Any]], sel):
    """Read *rows* as the ordinary wide or labeled table."""
    raw = pd.DataFrame([list(row) for row in rows[1:]], columns=list(rows[0]))
    if sel is None:
        handler.data_sha256 = _frame_fingerprint(raw)
        raw.columns = [str(c).strip() for c in raw.columns]
        if _has_label_column(raw):
            label_col = raw.columns[0]
            labels = raw[label_col].astype(str).str.strip()
            values = raw.drop(columns=[label_col])
            for col in values.columns:
                values[col] = pd.to_numeric(values[col], errors="coerce")
            valid = ~values.isna().all(axis=1)
            return labels.loc[valid].reset_index(drop=True), values.loc[valid].reset_index(drop=True)
        return None, handler.clean(raw)
    return _read_selection_auto(handler, None, selection=sel, raw=raw)


def _run_superplot_analysis(
    book: Any, sheet, handler: DataHandler, sel, config: PrismConfig, *,
    include_processed_data: bool,
) -> None:
    from .superplot import convert_long_table, looks_like_long_superplot

    rows = getattr(handler, "raw_rows", None)
    if not rows:
        raise ValueError("Select the SuperPlot table with its header row.")
    start_row = _selection_output_row(sel, len(rows) - 1)
    if getattr(handler, "convert_long_table", False) and looks_like_long_superplot(rows, config):
        wide = convert_long_table(rows, config)
        sheet.range((start_row, sel.column)).value = [["Wide Data"]]
        sheet.range((start_row + 1, sel.column)).value = wide
        start_row = start_row + 1 + len(wide) + 1
    result = _application_analysis.analyze_superplot(rows, config)
    config = result.render_config
    _application_analysis.build_analysis_writeback_plan(
        result,
        start_row=start_row,
        start_column=sel.column,
        image_name=_next_plot_name(sheet, book=book),
        include_processed_data=include_processed_data,
    )
    inserted_pictures = _execute_analysis_writeback(book, sheet, result)
    _register_writeback_artifacts(book, sheet, result, inserted_pictures, config)


def _run_quick_superplot(book: Any, sheet, sel, raw_frames: dict[int, pd.DataFrame]) -> None:
    from .superplot import parse_table

    handler = DataHandler()
    raw = raw_frames.pop(id(sel), None)
    if raw is None:
        raw = cast(pd.DataFrame, sel.options(pd.DataFrame, header=1, index=False).value)
    rows = _table_cells(raw)
    handler.raw_rows = rows
    handler.convert_long_table = False  # Quick Run never rewrites the sheet
    handler.data_sha256 = _frame_fingerprint(raw)
    handler._selection_ref = sel
    from .last_run import load_last_run

    last = load_last_run()
    table = parse_table(rows, last.config if last is not None else PrismConfig())
    config, repeated = quick_run_config(table.groups, None)
    config.data_sha256 = handler.data_sha256
    _set_source(config, sel)
    handler.config = config
    _run_superplot_analysis(
        book, sheet, handler, sel, config, include_processed_data=True,
    )
    book.app.status_bar = quick_status(
        f"XSTARS: SuperPlot — {len(table.groups)} group(s)", repeated
    )


def _table_cells(raw: pd.DataFrame) -> list[list[Any]]:
    """A selection read with its header row as rows of cells (blanks → None)."""
    from .tools.reshape import is_blank

    # An empty header cell can reach pandas as the text "None" or "nan".
    header = [
        None if is_blank(name) or str(name).strip() in ("None", "nan") else name
        for name in raw.columns
    ]
    rows = raw.astype(object).where(raw.notna(), None).values.tolist()
    return [header] + rows


def _has_label_column(df: pd.DataFrame) -> bool:
    """Check if the first column of a raw DataFrame contains non-numeric labels."""
    first_col = pd.Series(df.iloc[:, 0])
    numeric = pd.Series(pd.to_numeric(first_col, errors="coerce"))
    # If more than half the values failed numeric conversion, it's a label column
    return bool(numeric.isna().sum() > len(first_col) // 2)


def _blank_cell(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _range_has_data(selection, raw: pd.DataFrame | None = None) -> bool:
    row_count = selection.rows.count
    if isinstance(row_count, int) and row_count <= 1:
        return False
    if raw is not None:
        if raw.empty:
            return False
        cells = list(raw.columns) + raw.to_numpy().ravel().tolist()
        return not all(_blank_cell(cell) or pd.isna(cell) for cell in cells)
    # A nonblank first cell proves this is not an all-empty matrix, without
    # a full host read. Blank first cells still require the exact full check.
    first = selection[0, 0].value
    if isinstance(first, (str, int, float, bool)) and not _blank_cell(first):
        return True
    value = selection.value
    if isinstance(value, list):
        cells = [cell for row in value for cell in (row if isinstance(row, list) else [row])]
        return not all(_blank_cell(cell) for cell in cells)
    return not _blank_cell(value)


def _read_valid_selection(book: Any):
    """Treat shapes, missing selections and disjoint ranges as no data range."""
    try:
        selection = book.selection
        if selection is None or not callable(getattr(selection, "options", None)):
            return None
        if not isinstance(selection.row, int) or not isinstance(selection.column, int):
            return None
        if not _range_has_data(selection):
            return None
        areas = getattr(getattr(selection, "api", None), "Areas", None)
        count = getattr(areas, "Count", 1)
        if isinstance(count, int) and count != 1:
            return None
        return selection
    except (AttributeError, TypeError) as exc:
        _ARTIFACT_LOGGER.debug("Selection is not a worksheet range: %s", exc)
        return None
    except Exception:
        _ARTIFACT_LOGGER.warning("Failed to read worksheet selection", exc_info=True)
        raise


# B1 remains provisional until Windows spike; B2 can be selected locally.
_WINDOWS_SELECTION_MODE = "inputbox"


def _prompt_range_windows(book: Any, sheet, title: str, message: str, parent_root=None):
    while True:
        try:
            result = book.app.api.InputBox(message, title, Type=8)
        except Exception:
            return None
        if result is None or result is False:
            return None
        try:
            count = getattr(getattr(result, "Areas", None), "Count", 1)
            parent_name = getattr(getattr(result, "Worksheet", None), "Name", sheet.name)
            if (isinstance(count, int) and count != 1) or (
                isinstance(parent_name, str) and parent_name != sheet.name
            ):
                raise ValueError("Choose one continuous range on the active worksheet.")
            address = result.Address
            if not isinstance(address, str) or not _A1_RANGE_RE.fullmatch(address):
                raise ValueError("Enter an A1-style range on the active worksheet.")
            rng = sheet.range(address)
            if not _range_has_data(rng):
                raise ValueError("Select more than one row with nonempty data and headers.")
            return rng
        except Exception as exc:
            _show_error(book, f"Invalid Range: {exc} Please try again.", parent_root=parent_root)


def _prompt_data_range(book: Any, sheet, title: str, message: str, parent_root=None,
                       raw_frames: dict[int, pd.DataFrame] | None = None):
    if sys.platform == "darwin" or _WINDOWS_SELECTION_MODE == "a1":
        picked = _prompt_range_macos(book, sheet, title, message, parent_root)
        if picked is not None and raw_frames is not None:
            raw_frames[id(picked[0])] = picked[1]
        return picked[0] if picked is not None else None
    if parent_root is not None:
        parent_root.grab_release()
    try:
        return _prompt_range_windows(book, sheet, title, message, parent_root=parent_root)
    finally:
        if parent_root is not None:
            parent_root.grab_set()
            parent_root.lift()


def _analysis_settings(book: Any, preset_type: ExperimentPreset | None = None):
    handler = DataHandler()
    selection = _read_valid_selection(book)
    base_config = PrismConfig.load()
    if preset_type is not None:
        base_config.experiment_preset = preset_type

    raw_frames: dict[int, pd.DataFrame] = {}

    def read_summary(sel):
        raw = raw_frames.pop(id(sel), None)
        if raw is None:
            raw = cast(pd.DataFrame, sel.options(pd.DataFrame, header=1, index=False).value)
        rows = _table_cells(raw)
        handler.raw_rows = rows
        handler.raw_frame = raw
        handler.used_superplot_summary = False
        use_superplot = (
            preset_type is ExperimentPreset.SUPERPLOT
            or _looks_like_superplot_rows(rows, base_config)
        )
        if use_superplot:
            return _superplot_summary(handler, sel, raw, rows, base_config)
        labels, frame = _read_selection_auto(handler, book, selection=sel, raw=raw)
        handler.validate(frame)
        # What the run reads; a grouped chart takes its cluster names from a
        # first column of numbers itself (see ``_run_labeled``).
        payload = (labels, frame, sel.sheet, sel, handler.data_sha256)

        def view(names, values, has_label_column):
            return SelectionSummary(handler.group_names(values),
                                    handler.group_sizes(values),
                                    f"{sel.sheet.name}!{sel.address}",
                                    has_label_column, payload,
                                    row_labels=[] if names is None else list(names),
                                    looks_ordinal=frame_looks_ordinal(values),
                                    raw_rows=rows,
                                    column_names=[str(cell).strip() if cell is not None else ""
                                                  for cell in rows[0]])

        shown = view(labels, frame, labels is not None)
        if labels is None:
            names, values = _application_analysis.first_column_as_labels(frame)
            if names is not None:
                shown.numeric_clusters = view(names, values, False)
        return shown

    initial = read_summary(selection) if selection is not None else None
    if initial is not None:
        groups = initial.group_names
        if preset_type is not None:
            # control (LDH: spontaneous release), blank, LDH maximum release
            _application_analysis.fill_preset_groups(base_config, groups)
        if not base_config.preset_control_group and groups:
            base_config.preset_control_group = _application_analysis.guess_preset_control(
                base_config.experiment_preset, groups)
        if initial.has_label_column and preset_type is not ExperimentPreset.SUPERPLOT:
            if preset_type is None:
                base_config.experiment_preset = ExperimentPreset.WB
            if base_config.experiment_preset in (ExperimentPreset.WB, ExperimentPreset.QPCR):
                base_config.preset_has_reference = True

    def provider():
        while True:
            sel = _prompt_data_range(
                book, book.sheets.active, "XSTARS — Select Data",
                "Select a continuous data range with headers (A1:C6):",
                parent_root=dialog._root, raw_frames=raw_frames,
            )
            if sel is None:
                return None
            try:
                return read_summary(sel)
            except (ValueError, TypeError) as exc:
                _show_error(book, str(exc), parent_root=dialog._root)

    dialog = SettingsDialog(
        initial.group_names if initial else [], initial.group_sizes if initial else {},
        base_config=base_config, selection_label=initial.label if initial else None,
        request_selection=provider, row_labels=initial.row_labels if initial else None,
        looks_ordinal=initial.looks_ordinal if initial else False,
        numeric_clusters=initial.numeric_clusters if initial else None,
        raw_rows=initial.raw_rows if initial else None,
        nested_suggested=initial.nested_suggested if initial else False,
        column_names=initial.column_names if initial else None,
        table_layout=initial.table_layout if initial else "",
    )
    dialog.selected_payload = initial.payload if initial else None
    if initial is not None and initial.raw_rows is not None:
        dialog.raw_rows = [list(row) for row in initial.raw_rows]
    config = dialog.show()
    if config is None or dialog.selected_payload is None:
        return None
    labels, frame, sheet, sel, data_sha256 = dialog.selected_payload
    handler._selection_ref = sel
    handler.raw_rows = getattr(dialog, "raw_rows", None) or getattr(handler, "raw_rows", None)
    handler.convert_long_table = bool(getattr(dialog, "convert_long_table", False))
    if (
        config.experiment_preset is not ExperimentPreset.SUPERPLOT
        and getattr(handler, "used_superplot_summary", False)
    ):
        raw_frame = getattr(handler, "raw_frame", None)
        if raw_frame is not None:
            labels, frame = _read_selection_auto(
                handler, None, selection=sel, raw=raw_frame.copy()
            )
        elif handler.raw_rows:
            labels, frame = _standard_from_rows(handler, handler.raw_rows, sel)
        handler.validate(frame)
    config.data_sha256 = data_sha256
    _set_source(config, sel)
    return config, handler, labels, frame, sheet, sel


def _run_preset_impl(book: Any, preset_type: ExperimentPreset) -> None:
    """Like _run_impl but pre-selects the experiment preset."""
    chosen = _analysis_settings(book, preset_type)
    if chosen is None:
        return
    config, handler, wb_labels, df_wide, sheet, sel = chosen

    if config.experiment_preset is ExperimentPreset.SUPERPLOT:
        _run_superplot_analysis(book, sheet, handler, sel, config, include_processed_data=True)
        return

    if _run_labeled(book, sheet, handler, wb_labels, df_wide, config):
        return

    result = _application_analysis.analyze_dataframe(df_wide, config)
    config = result.render_config
    _application_analysis.build_analysis_writeback_plan(
        result,
        start_row=_selection_output_row(sel, len(df_wide)),
        start_column=sel.column,
        image_name=_next_plot_name(sheet, book=book),
        curve_image_name=_next_plot_name(sheet, "XSTARS_Plot_Curve", book=book),
        include_processed_data=True,
    )
    inserted_pictures = _execute_analysis_writeback(book, sheet, result)
    _register_writeback_artifacts(book, sheet, result, inserted_pictures, config)


def _run_labeled(
    book: Any, sheet, handler: DataHandler, labels, df_wide, config, quick: str = ""
) -> bool:
    """Run the analysis of a labeled table when one applies; True if it ran.

    A grouped chart (one figure, the labels as clusters) when chosen, else
    the per-target WB/qPCR analysis.
    """
    labels, df_wide = _application_analysis.grouped_labels(labels, df_wide, config)
    if _application_analysis.uses_grouped_chart(labels, config):
        _run_grouped(book, sheet, handler, labels, df_wide, config, quick=quick)
        return True
    if not _application_analysis.uses_labeled_rows(labels, config):
        return False
    if config.experiment_preset is ExperimentPreset.WB:
        _run_wb_labeled(book, sheet, handler, labels, df_wide, config, quick=quick)
    else:
        _run_qpcr_labeled(book, sheet, handler, labels, df_wide, config, quick=quick)
    return True


def _run_grouped(
    book: Any, sheet, handler: DataHandler, labels, df_wide, config, quick: str = ""
) -> None:
    """One grouped chart with its statistics, written under the selection."""
    sel = handler._selection_ref
    result = _application_analysis.analyze_grouped_frame(labels, df_wide, config)
    config = result.render_config
    _application_analysis.build_analysis_writeback_plan(
        result,
        start_row=_selection_output_row(sel, len(df_wide)),
        start_column=sel.column,
        image_name=_next_plot_name(sheet, book=book),
        include_processed_data=result.preset is not None,
    )
    result.writeback_plan.status_message = quick_status(
        result.writeback_plan.status_message, quick
    )
    inserted_pictures = _execute_analysis_writeback(book, sheet, result)
    _register_writeback_artifacts(book, sheet, result, inserted_pictures, config)


def _run_wb_labeled(
    book: Any,
    sheet,
    handler: DataHandler,
    labels: pd.Series,
    df_numeric: pd.DataFrame,
    config: PrismConfig,
    quick: str = "",
) -> None:
    """WB labeled reference mode: produce one figure per target protein."""
    from .presets.wb import WBPreset

    preset = cast(Any, WBPreset())
    options = _build_preset_options(config)
    target_dfs = preset.transform_labeled(labels, df_numeric, options)

    if config.y_label == "Value":
        config = replace(config, y_label=preset.default_y_label)

    sel = handler._selection_ref
    # Each target under the data: its figure, then its tables.
    stats_start_row = sel.row + sel.rows.count + 2
    stats_col = sel.column

    layout_notices: list[str] = []
    for protein_name, fold_df in target_dfs:
        handler.validate(fold_df)

        engine = StatsEngine(config)
        stats_result = engine.analyze(fold_df)

        # Set title to protein name
        plot_config = PrismConfig(
            **{
                f.name: getattr(config, f.name)
                for f in config.__dataclass_fields__.values()
            }
        )
        plot_config.title = protein_name

        plotter = PlotEngine(plot_config)
        fig = plotter.plot(fold_df, stats_result)

        notice = layout_notice(fig)
        if notice and notice not in layout_notices:
            layout_notices.append(notice)
        fixed_name = f"XSTARS_Plot_{protein_name}"
        pic_name, update_picture = _labeled_picture_target(book, sheet, fixed_name)
        pic = sheet.pictures.add(
            fig,
            export_options=canvas_export_options(fig),
            name=pic_name,
            update=update_picture,
            left=sheet.range((stats_start_row, stats_col)).left,
            top=sheet.range((stats_start_row, stats_col)).top,
        )
        _register_artifact_best_effort(
            book, sheet, pic, pic_name, fold_df, plot_config, stats_result
        )

        if config.export_path:
            from pathlib import Path

            p = Path(config.export_path)
            export_path = str(p.with_stem(f"{p.stem}_{protein_name}"))
            export_figure(fig, export_path, config.export_dpi)

        stats_start_row = _row_after_picture(sheet, stats_start_row, stats_col, pic)

        # Write processed data
        if config.output_data:
            stats_start_row = _write_transformed_data(
                sheet,
                stats_start_row,
                stats_col,
                fold_df,
                f"Processed Data — {protein_name}",
            )

        # Stats table
        if config.output_stats:
            stats_df = stats_result.to_dataframe()
            dest = sheet.range((stats_start_row, stats_col))
            dest.value = [[protein_name]]
            stats_start_row += 1
            dest = sheet.range((stats_start_row, stats_col))
            dest.value = [stats_df.columns.tolist()] + stats_df.values.tolist()
            stats_start_row += len(stats_df) + 2
            stats_start_row = _write_stats_summary(
                sheet, stats_start_row, stats_col, stats_result
            )

    book.app.status_bar = quick_status(
        f"XSTARS: WB labeled mode — {len(target_dfs)} target(s) analyzed"
        + f" · reference {_application_analysis.labeled_reference(labels, config)}"
        + "".join(f" | {notice}" for notice in layout_notices),
        quick,
    )


def _run_qpcr_labeled(
    book: Any,
    sheet,
    handler: DataHandler,
    labels: pd.Series,
    df_numeric: pd.DataFrame,
    config: PrismConfig,
    quick: str = "",
) -> None:
    """qPCR labeled reference mode: produce one figure per target gene."""
    from .presets.qpcr import QPCRPreset

    preset = cast(Any, QPCRPreset())
    options = _build_preset_options(config)
    target_dfs = preset.transform_labeled(labels, df_numeric, options)

    if config.y_label == "Value":
        config = replace(config, y_label=preset.default_y_label)

    sel = handler._selection_ref
    # Each target under the data: its figure, then its tables.
    stats_start_row = sel.row + sel.rows.count + 2
    stats_col = sel.column

    layout_notices: list[str] = []
    for gene_name, fold_df in target_dfs:
        handler.validate(fold_df)

        engine = StatsEngine(config)
        stats_result = engine.analyze(
            _application_analysis.stats_input_frame(fold_df, config)
        )

        # Set title to gene name
        plot_config = PrismConfig(
            **{
                f.name: getattr(config, f.name)
                for f in config.__dataclass_fields__.values()
            }
        )
        plot_config.title = gene_name

        plotter = PlotEngine(plot_config)
        fig = plotter.plot(fold_df, stats_result)

        notice = layout_notice(fig)
        if notice and notice not in layout_notices:
            layout_notices.append(notice)
        fixed_name = f"XSTARS_Plot_{gene_name}"
        pic_name, update_picture = _labeled_picture_target(book, sheet, fixed_name)
        pic = sheet.pictures.add(
            fig,
            export_options=canvas_export_options(fig),
            name=pic_name,
            update=update_picture,
            left=sheet.range((stats_start_row, stats_col)).left,
            top=sheet.range((stats_start_row, stats_col)).top,
        )
        _register_artifact_best_effort(
            book, sheet, pic, pic_name, fold_df, plot_config, stats_result
        )

        if config.export_path:
            from pathlib import Path

            p = Path(config.export_path)
            export_path = str(p.with_stem(f"{p.stem}_{gene_name}"))
            export_figure(fig, export_path, config.export_dpi)

        stats_start_row = _row_after_picture(sheet, stats_start_row, stats_col, pic)

        # Write processed data
        if config.output_data:
            stats_start_row = _write_transformed_data(
                sheet,
                stats_start_row,
                stats_col,
                fold_df,
                f"Processed Data — {gene_name}{_application_analysis.PROCESSED_DATA_SUFFIX}",
            )

        # Stats table
        if config.output_stats:
            stats_df = _application_analysis.qpcr_stats_table(
                stats_result.to_dataframe()
            )
            dest = sheet.range((stats_start_row, stats_col))
            dest.value = [[gene_name]]
            stats_start_row += 1
            dest = sheet.range((stats_start_row, stats_col))
            dest.value = [stats_df.columns.tolist()] + stats_df.values.tolist()
            stats_start_row += len(stats_df) + 2
            stats_start_row = _write_stats_summary(
                sheet, stats_start_row, stats_col, stats_result
            )

    book.app.status_bar = quick_status(
        f"XSTARS: qPCR labeled mode — {len(target_dfs)} gene(s) analyzed"
        + f" · reference {_application_analysis.labeled_reference(labels, config)}"
        + "".join(f" | {notice}" for notice in layout_notices),
        quick,
    )


def _read_selection_auto(handler: DataHandler, book: Any, *, selection=None,
                         raw: pd.DataFrame | None = None):
    """Read Excel selection, auto-detecting a label column in the first column.

    Returns (wb_labels, df_wide) where wb_labels is a Series of string labels
    if a label column was detected, or None otherwise.
    """
    import pandas as pd

    sel = selection if selection is not None else book.selection
    if raw is None:
        raw = cast(pd.DataFrame, sel.options(pd.DataFrame, header=1, index=False).value)
    handler.data_sha256 = _frame_fingerprint(raw)
    raw.columns = [str(c).strip() for c in raw.columns]
    handler._selection_ref = sel

    if _has_label_column(raw):
        label_col = raw.columns[0]
        wb_labels = raw[label_col].astype(str).str.strip()
        df_wide = raw.drop(columns=[label_col])
        for col in df_wide.columns:
            df_wide[col] = pd.to_numeric(df_wide[col], errors="coerce")
        valid = ~df_wide.isna().all(axis=1)
        wb_labels = wb_labels.loc[valid].reset_index(drop=True)
        df_wide = df_wide.loc[valid].reset_index(drop=True)
        return wb_labels, df_wide

    return None, handler.clean(raw)


def _run_impl(book: Any) -> None:
    chosen = _analysis_settings(book)
    if chosen is None:
        return
    config, handler, wb_labels, df_wide, sheet, sel = chosen

    if config.experiment_preset is ExperimentPreset.SUPERPLOT:
        _run_superplot_analysis(book, sheet, handler, sel, config, include_processed_data=False)
        return

    if _run_labeled(book, sheet, handler, wb_labels, df_wide, config):
        return

    result = _application_analysis.analyze_dataframe(df_wide, config)
    config = result.render_config
    _application_analysis.build_analysis_writeback_plan(
        result,
        start_row=_selection_output_row(sel, len(df_wide)),
        start_column=sel.column,
        image_name=_next_plot_name(sheet, book=book),
        curve_image_name=_next_plot_name(sheet, "XSTARS_Plot_Curve", book=book),
        include_processed_data=False,
    )
    inserted_pictures = _execute_analysis_writeback(book, sheet, result)
    _register_writeback_artifacts(book, sheet, result, inserted_pictures, config)


def _run_quick_impl(book: Any) -> None:
    raw_frames: dict[int, pd.DataFrame] = {}
    sel = _read_valid_selection(book)
    if sel is None:
        sel = _prompt_data_range(book, book.sheets.active, "XSTARS Quick Run",
                                 "Select data with headers (A1:C6):", raw_frames=raw_frames)
    if sel is None:
        return
    sheet = sel.sheet

    from .last_run import load_last_run

    last = load_last_run()
    if last is not None and last.config.experiment_preset is ExperimentPreset.SUPERPLOT:
        _run_quick_superplot(book, sheet, sel, raw_frames)
        return

    handler = DataHandler()
    labels, df_wide = _read_selection_auto(handler, book, selection=sel,
                                          raw=raw_frames.pop(id(sel), None))
    handler.validate(df_wide)
    if labels is None and repeats_grouped_chart():
        labels, df_wide = _application_analysis.first_column_as_labels(df_wide)
    config, repeated = quick_run_config(handler.group_names(df_wide), labels)
    config.data_sha256 = handler.data_sha256
    _set_source(config, sel)
    handler.config = config
    if _run_labeled(book, sheet, handler, labels, df_wide, config, quick=repeated):
        return

    result = _application_analysis.analyze_dataframe(df_wide, config)
    config = result.render_config
    _application_analysis.build_analysis_writeback_plan(
        result,
        start_row=_selection_output_row(sel, len(df_wide)),
        start_column=sel.column,
        image_name=_next_plot_name(sheet, book=book),
        curve_image_name=_next_plot_name(sheet, "XSTARS_Plot_Curve", book=book),
        include_processed_data=False,
    )
    # After the plan is built: building it replaces the status.
    result.writeback_plan.status_message = quick_status(
        result.writeback_plan.status_message, repeated
    )
    inserted_pictures = _execute_analysis_writeback(book, sheet, result)
    _register_writeback_artifacts(book, sheet, result, inserted_pictures, config)


_EXPORT_FAILED_MESSAGE = (
    "The image could not be exported.\n\n"
    "Click an XSTARS chart on the sheet, then run Export Image again. "
    "If it still fails, run the analysis again to redraw the chart."
)


def run_export() -> None:
    """Export every valid artifact-backed XSTARS picture on the active sheet."""
    book = xw.Book.caller()
    try:
        _run_export_impl(book)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception as exc:
        # Not a data problem: say what to do, keep the details in the log.
        log_error("Excel", traceback.format_exc())
        _show_error(book, f"{_EXPORT_FAILED_MESSAGE}\n\n({type(exc).__name__})")


def _artifact_identity_for_picture(
    book: Any, sheet, picture
) -> artifacts.ArtifactIdentity:
    """Build the exact persisted identity for one xlwings picture."""
    sheet_name = getattr(sheet, "name", None)
    picture_name = getattr(picture, "name", None)
    if not isinstance(sheet_name, str) or not sheet_name.strip():
        raise ValueError("Worksheet identity is unavailable for artifact export")
    if not isinstance(picture_name, str) or not picture_name.strip():
        raise ValueError("Picture identity is unavailable for artifact export")
    return artifacts.ArtifactIdentity(
        workbook=_workbook_artifact_identifier(book),
        sheet=sheet_name,
        picture=picture_name,
    )


def _get_selected_shapes(book: Any) -> list:
    """Return host export candidates.

    On macOS this means every valid artifact-backed XSTARS picture on the
    active sheet; Excel picture selection is intentionally not consulted.
    """
    global _LAST_ARTIFACT_DISCOVERY_ERRORS
    _LAST_ARTIFACT_DISCOVERY_ERRORS = []
    if sys.platform == "darwin":
        # Excel for Mac exposes appscript rather than COM.  Do not touch
        # book.app.api/ShapeRange: only validated artifact-backed pictures are
        # eligible for the reconstruction export path.
        sheet = book.sheets.active
        pictures = []
        for picture in sheet.pictures:
            picture_name = getattr(picture, "name", "")
            if not isinstance(picture_name, str) or not picture_name.startswith(
                "XSTARS_"
            ):
                continue
            try:
                identity = _artifact_identity_for_picture(book, sheet, picture)
                artifacts.load_artifact(identity)
            except artifacts.ArtifactError as exc:
                _LAST_ARTIFACT_DISCOVERY_ERRORS.append(exc)
                _ARTIFACT_LOGGER.info(
                    "Skipping macOS picture without a valid rebuild artifact (%s): %s",
                    picture_name,
                    exc,
                )
                continue
            except ValueError as exc:
                identity_error = artifacts.ArtifactIdentityError(str(exc))
                _LAST_ARTIFACT_DISCOVERY_ERRORS.append(identity_error)
                _ARTIFACT_LOGGER.info(
                    "Skipping macOS picture with an invalid identity (%s): %s",
                    picture_name,
                    exc,
                )
                continue
            pictures.append(picture)
        return pictures

    # Preserve the existing Windows ShapeRange-first behavior and fallback.
    try:
        sel = book.app.api.Selection
        _shape_type = sel.ShapeRange.Item(1).Type  # succeeds only for shape selection
        return [sel.ShapeRange.Item(i) for i in range(1, sel.ShapeRange.Count + 1)]
    except Exception as exc:
        _ARTIFACT_LOGGER.debug("ShapeRange selection unavailable: %s", exc)
    # Fallback: find XSTARS charts on the active sheet
    sheet = book.selection.sheet
    pics = [p for p in sheet.pictures if p.name.startswith("XSTARS_Plot")]
    if pics:
        # Shapes, like the selection branch: picture.api is Excel's legacy
        # Picture object, which has no LockAspectRatio/CopyPicture(1, 2).
        return [sheet.api.Shapes(p.name) for p in pics]
    return []


def _export_shape_highres(shape, save_path: str, dpi: int) -> None:
    """Export a single COM Shape object at the requested DPI.

    Strategy: temporarily scale the shape up so that CopyPicture(xlBitmap)
    captures at higher resolution, then restore original dimensions.
    """
    import time

    from PIL import ImageGrab

    scale = dpi / 96.0
    orig_w = shape.Width
    orig_h = shape.Height
    orig_left = shape.Left
    orig_top = shape.Top
    lock_aspect = shape.LockAspectRatio
    shape.LockAspectRatio = 0  # msoFalse — allow independent scaling

    try:
        shape.Width = orig_w * scale
        shape.Height = orig_h * scale

        # CopyPicture: Appearance=1 (xlScreen), Format=2 (xlBitmap)
        shape.CopyPicture(1, 2)
        time.sleep(0.3)  # let clipboard settle

        clipboard_image = ImageGrab.grabclipboard()
        if clipboard_image is None or isinstance(clipboard_image, list):
            raise RuntimeError("Could not capture image from clipboard.")
        img = cast(Any, clipboard_image)

        ext = save_path.rsplit(".", 1)[-1].lower()
        if ext == "pdf":
            img.save(save_path, "PDF", resolution=dpi)
        elif ext in ("tif", "tiff"):
            img.save(save_path, "TIFF", dpi=(dpi, dpi), compression="tiff_lzw")
        elif ext == "jpg" or ext == "jpeg":
            img.convert("RGB").save(save_path, "JPEG", dpi=(dpi, dpi), quality=95)
        else:
            img.save(save_path, "PNG", dpi=(dpi, dpi))
    finally:
        # Restore original size
        shape.LockAspectRatio = 0
        shape.Width = orig_w
        shape.Height = orig_h
        shape.Left = orig_left
        shape.Top = orig_top
        shape.LockAspectRatio = lock_aspect


def _show_export_dialog() -> tuple[str, int] | None:
    """Show export dialog with format, DPI, and path options. Returns (path, dpi) or None."""
    tk = import_module("tkinter")
    filedialog = import_module("tkinter.filedialog")
    tk_ttk = import_module("tkinter.ttk")
    ttkb = _ttkb if HAS_TTKB else None

    _FORMAT_MAP = {
        "PNG image": ("png", ".png"),
        "TIFF image": ("tiff", ".tif"),
        "JPEG image": ("jpg", ".jpg"),
        "SVG image": ("svg", ".svg"),
        "PDF document": ("pdf", ".pdf"),
    }
    _DPI_OPTIONS = ["150", "300", "600", "1200"]

    result = {}

    # No fixed size: at Windows display scaling above 100 % the widgets grow
    # but a fixed pixel size does not, which cut off the buttons. The window
    # is sized to its content below, before it is shown.
    root = ttkb.Window(title="Export Image", themename="cosmo") if ttkb else tk.Tk()
    if not ttkb:
        root.title("Export Image")
    root.resizable(False, False)
    try:
        root.attributes("-topmost", True)
    except Exception as exc:
        # Same graceful degradation as the error dialog (plan T2.4): the
        # topmost hint is best-effort only.
        _ARTIFACT_LOGGER.debug("Tk topmost hint unavailable: %s", exc)

    frame = ttkb.Frame(root, padding=15) if ttkb else tk.Frame(root, padx=15, pady=15)
    frame.pack(fill="both", expand=True)

    Label: Any = ttkb.Label if ttkb else tk.Label
    Entry: Any = ttkb.Entry if ttkb else tk.Entry
    Combo: Any = ttkb.Combobox if ttkb else tk_ttk.Combobox

    # Format
    Label(frame, text="Format:").grid(row=0, column=0, sticky="w", pady=(0, 8))
    fmt_var = tk.StringVar(value="PNG image")
    fmt_combo = Combo(
        frame,
        textvariable=fmt_var,
        values=list(_FORMAT_MAP.keys()),
        state="readonly",
        width=20,
    )
    fmt_combo.grid(row=0, column=1, columnspan=2, sticky="w", pady=(0, 8), padx=(8, 0))

    # DPI
    Label(frame, text="DPI:").grid(row=1, column=0, sticky="w", pady=(0, 8))
    dpi_var = tk.StringVar(value="300")
    dpi_combo = Combo(
        frame, textvariable=dpi_var, values=_DPI_OPTIONS, state="readonly", width=20
    )
    dpi_combo.grid(row=1, column=1, columnspan=2, sticky="w", pady=(0, 8), padx=(8, 0))

    # Output path
    Label(frame, text="Save to:").grid(row=2, column=0, sticky="w", pady=(0, 8))
    path_var = tk.StringVar(value="")
    path_entry = Entry(frame, textvariable=path_var, width=30)
    path_entry.grid(row=2, column=1, sticky="ew", pady=(0, 8), padx=(8, 0))

    def browse():
        _, ext = _FORMAT_MAP.get(fmt_var.get(), ("png", ".png"))
        fmt_label = fmt_var.get()
        path = filedialog.asksaveasfilename(
            defaultextension=ext,
            filetypes=[(fmt_label, f"*{ext}"), ("All files", "*.*")],
            title="Save As",
            parent=root,
        )
        if path:
            path_var.set(path)

    if ttkb:
        ttkb.Button(
            frame, text="Browse...", command=browse, bootstyle="secondary"
        ).grid(row=2, column=2, sticky="w", pady=(0, 8), padx=(4, 0))
    else:
        tk.Button(frame, text="Browse...", command=browse).grid(
            row=2, column=2, sticky="w", pady=(0, 8), padx=(4, 0)
        )

    # Auto-update extension when format changes
    def on_fmt_change(_event=None):
        cur = path_var.get()
        if cur:
            _, ext = _FORMAT_MAP.get(fmt_var.get(), ("png", ".png"))
            from pathlib import Path

            path_var.set(str(Path(cur).with_suffix(ext)))

    fmt_combo.bind("<<ComboboxSelected>>", on_fmt_change)

    frame.columnconfigure(1, weight=1)

    def on_export():
        path = path_var.get().strip()
        if not path:
            browse()
            path = path_var.get().strip()
        if path:
            try:
                dpi = int(dpi_var.get())
            except (TypeError, ValueError):
                from tkinter import messagebox

                messagebox.showerror(
                    "Invalid DPI",
                    "DPI must be an integer, for example 300.",
                    parent=root,
                )
                return
            _, ext = _FORMAT_MAP.get(fmt_var.get(), ("png", ".png"))
            result["path"] = _ensure_export_extension(path, ext)
            result["dpi"] = dpi
        root.destroy()

    def on_cancel():
        root.destroy()

    btn_frame = ttkb.Frame(frame) if ttkb else tk.Frame(frame)
    btn_frame.grid(row=3, column=0, columnspan=3, sticky="e", pady=(12, 0))

    if ttkb:
        ttkb.Button(
            btn_frame, text="Export", bootstyle="primary", command=on_export, width=10
        ).pack(side="right", padx=(8, 0))
        ttkb.Button(
            btn_frame, text="Cancel", bootstyle="secondary", command=on_cancel, width=10
        ).pack(side="right")
    else:
        tk.Button(btn_frame, text="Export", command=on_export, width=10).pack(
            side="right", padx=(8, 0)
        )
        tk.Button(btn_frame, text="Cancel", command=on_cancel, width=10).pack(
            side="right"
        )

    # Size to the content (whatever the display scaling) and center on screen.
    root.update_idletasks()
    w = max(root.winfo_reqwidth(), frame.winfo_reqwidth())
    h = max(root.winfo_reqheight(), frame.winfo_reqheight())
    x = max(0, (root.winfo_screenwidth() - w) // 2)
    y = max(0, (root.winfo_screenheight() - h) // 2)
    root.geometry(f"{w}x{h}+{x}+{y}")

    # Silence fd 2 for the modal loop: the same Tcl/Tk keyboard noise that
    # motivated the A1-dialog silencing (DC2 N-1) fires while the user types
    # into this dialog, and xlwings would surface it as a run failure.
    with _silenced_stderr_fd():
        root.mainloop()

    if "path" in result:
        return result["path"], result["dpi"]
    return None


def _export_artifact_picture(
    book: Any,
    sheet,
    picture,
    save_path: str,
    dpi: int,
    identity: artifacts.ArtifactIdentity | None = None,
) -> None:
    """Atomically rebuild and export one artifact-backed picture.

    The payload is found by *identity* when given (Windows), else by the
    workbook path, sheet and picture name (macOS).
    """
    import tempfile
    from pathlib import Path

    target = Path(save_path)
    temp_path: Path | None = None
    try:
        if identity is None:
            identity = _artifact_identity_for_picture(book, sheet, picture)
        payload = artifacts.load_artifact(identity)
        try:
            fig = artifacts.rebuild_figure(payload)
        except artifacts.ArtifactError:
            raise
        except Exception as exc:
            raise artifacts.CorruptArtifactError(
                "The chart rebuild information could not be rendered."
            ) from exc

        # Matplotlib infers the format from the suffix.  Export beside the
        # destination and replace only after success so failures cannot expose
        # a partial output file or overwrite an existing valid export.
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=target.suffix,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
        _refresh_source_workbook(fig, book)
        export_figure(fig, str(temp_path), dpi)
        os.replace(temp_path, target)
        temp_path = None
    finally:
        if temp_path is not None:
            with suppress(OSError):
                temp_path.unlink()


def _run_export_impl(book: Any) -> None:
    """Export all valid active-sheet artifacts on macOS, or selected Windows shapes."""
    global _LAST_ARTIFACT_DISCOVERY_ERRORS
    _LAST_ARTIFACT_DISCOVERY_ERRORS = []
    shapes = _get_selected_shapes(book)
    # macOS export is selection-agnostic: the user may have clicked a picture
    # (whose selection is not a Range and returns None on Mac), so derive the
    # target sheet from the active sheet, not from book.selection (DC2 B-3).
    macos_sheet = book.sheets.active if sys.platform == "darwin" else None
    if not shapes:
        if sys.platform == "darwin":
            if _LAST_ARTIFACT_DISCOVERY_ERRORS:
                message = _LAST_ARTIFACT_DISCOVERY_ERRORS[0].user_message
            else:
                message = (
                    "No exportable XSTARS chart was found.\n\n"
                    "macOS export only supports charts generated by this XSTARS "
                    "version with valid rebuild information. Please regenerate the "
                    "chart and try again."
                )
        else:
            message = (
                "No image selected.\n\n"
                "Please click on a picture in the spreadsheet first, then run Export."
            )
        _show_error(book, message)
        return

    dlg_result = _show_export_dialog()
    if dlg_result is None:
        return
    path, dpi = dlg_result

    from pathlib import Path

    as_shown = 0  # XSTARS charts exported without their data (Windows)
    for i, shape in enumerate(shapes):
        if len(shapes) == 1:
            save_path = path
        else:
            p = Path(path)
            save_path = str(p.with_stem(f"{p.stem}_{i + 1}"))
        if sys.platform == "darwin":
            try:
                _export_artifact_picture(book, macos_sheet, shape, save_path, dpi)
            except artifacts.ArtifactError as exc:
                _ARTIFACT_LOGGER.warning("macOS artifact export failed: %s", exc)
                _show_error(book, exc.user_message)
                return
        else:
            identity = _windows_artifact_identity(book, shape)
            if identity is not None:
                try:
                    _export_artifact_picture(
                        book, None, None, save_path, dpi, identity=identity
                    )
                    continue
                except artifacts.ArtifactError as exc:
                    _ARTIFACT_LOGGER.warning(
                        "Artifact export failed, exporting the picture as shown: %s",
                        exc,
                    )
            if _shape_name(shape).startswith("XSTARS_"):
                as_shown += 1
            _export_shape_highres(shape, save_path, dpi)

    status = f"XSTARS: Exported to {path} ({dpi} DPI)"
    if as_shown:
        status += (
            ". Exported as shown, without the data fingerprint: "
            "run the analysis again to redraw the chart."
        )
    _set_status_bar_safely(book, status)


def _shape_name(shape) -> str:
    try:
        name = shape.Name
    except Exception:
        return ""
    return name if isinstance(name, str) else ""


def _windows_artifact_identity(book: Any, shape) -> artifacts.ArtifactIdentity | None:
    """The payload identity behind a selected XSTARS chart, if it can be rebuilt.

    Rebuilding from the saved payload gives the same file as on macOS and WPS:
    full resolution, vector SVG/PDF, and the data fingerprint and provenance.
    Charts drawn by 1.7.0 carry a tag (see ``_tag_picture_with_payload``);
    older ones are found by the saved workbook's path, sheet and name. Other
    pictures, and charts without a payload, return None and are exported as
    shown on screen.
    """
    identity = _picture_tag_identity(shape)
    if identity is None:
        name = _shape_name(shape)
        if not name.startswith("XSTARS_"):
            return None
        try:
            parent = getattr(shape, "Parent", None)
            sheet_name = getattr(parent, "Name", None)
            sheet = (
                book.sheets[sheet_name]
                if isinstance(sheet_name, str)
                else book.sheets.active
            )
            identity = _artifact_identity_for_picture(book, sheet, sheet.pictures[name])
        except Exception as exc:  # unsaved workbook, renamed sheet ...
            _ARTIFACT_LOGGER.info("No rebuild payload for %s: %s", name, exc)
            return None
    try:
        artifacts.load_artifact(identity)
    except Exception as exc:
        _ARTIFACT_LOGGER.info("No rebuild payload for %s: %s", _shape_name(shape), exc)
        return None
    return identity


def about_text() -> str:
    """About box text. The version comes from the installed package, so a
    release only bumps ``xstars.__version__`` (no VBA rebuild needed)."""
    from . import __version__

    return (
        f"XSTARS v{__version__}\n\n"
        "Quick statistical analysis and publication-quality\n"
        "visualization inside Excel & WPS.\n\n"
        "Author: Yuxing Dai (Frank) -- SYSU\n"
        "Powered by scipy, pandas, matplotlib, seaborn & xlwings.\n\n"
        "License: MIT\n\n"
        "Documentation & source:\n"
        "https://github.com/Frankkk1912/xstars"
    )


def run_reset_settings() -> None:
    """Delete saved settings and restore defaults."""
    book = xw.Book.caller()
    try:
        from .config import DEFAULT_SETTINGS_PATH

        if DEFAULT_SETTINGS_PATH.exists():
            DEFAULT_SETTINGS_PATH.unlink()
        clear_last_run()
        try:
            book.app.macro("MsgBox")(
                "Settings have been reset to defaults.",
                64,  # vbInformation
                "XSTARS",
            )
        except Exception:
            book.app.status_bar = "XSTARS: Settings reset to defaults"
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_set_theme(theme_name: str) -> None:
    """Set the journal preset and persist it."""
    book = xw.Book.caller()
    try:
        from .config import JournalPreset

        preset = JournalPreset(theme_name)
        config = PrismConfig.load()
        config.journal_preset = preset
        config.save()
        label = {
            "none": "Default",
            "nature": "Nature",
            "science": "Science",
            "cell": "Cell",
            "lancet": "Lancet",
            "nejm": "NEJM",
            "jama": "JAMA",
            "bmj": "BMJ",
        }.get(theme_name, theme_name)
        book.app.status_bar = f"XSTARS: Theme set to {label}"
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_set_base_theme(theme_name: str) -> None:
    """Set the base visual theme and persist it."""
    book = xw.Book.caller()
    try:
        from .config import BaseTheme

        theme = BaseTheme(theme_name)
        config = PrismConfig.load()
        config.base_theme = theme
        config.save()
        book.app.status_bar = f"XSTARS: Base theme set to {theme_name.title()}"
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_set_palette(palette_name: str) -> None:
    """Set the color style (post-processing) and persist it."""
    book = xw.Book.caller()
    try:
        from .config import PalettePreset
        from .styles import get_palette

        preset = PalettePreset(palette_name)
        config = PrismConfig.load()
        config.palette_preset = preset
        config.palette = get_palette(preset, config.journal_palette)
        config.save()
        label = "Original" if palette_name == "default" else palette_name.title()
        book.app.status_bar = f"XSTARS: Color style set to {label}"
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_set_journal_palette(palette_name: str) -> None:
    """Set the journal color palette and persist it."""
    book = xw.Book.caller()
    try:
        from .config import JournalPalette
        from .styles import get_palette

        jp = JournalPalette(palette_name)
        config = PrismConfig.load()
        config.journal_palette = jp
        config.palette = get_palette(config.palette_preset, jp)
        config.save()
        label = "Default" if palette_name == "default" else palette_name.upper()
        book.app.status_bar = f"XSTARS: Journal palette set to {label}"
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


# ── Standalone (frozen exe) wrappers ──────────────────────────────────────
# These are called by RunFrozenPython which can only pass simple string args.
# Each wraps a parameterized setter with a fixed argument.


def run_set_base_theme_classic() -> None:
    run_set_base_theme("classic")


def run_set_base_theme_bw() -> None:
    run_set_base_theme("bw")


def run_set_base_theme_minimal() -> None:
    run_set_base_theme("minimal")


def run_set_base_theme_dark() -> None:
    run_set_base_theme("dark")


def run_set_theme_none() -> None:
    run_set_theme("none")


def run_set_theme_nature() -> None:
    run_set_theme("nature")


def run_set_theme_science() -> None:
    run_set_theme("science")


def run_set_theme_cell() -> None:
    run_set_theme("cell")


def run_set_theme_lancet() -> None:
    run_set_theme("lancet")


def run_set_theme_nejm() -> None:
    run_set_theme("nejm")


def run_set_theme_jama() -> None:
    run_set_theme("jama")


def run_set_theme_bmj() -> None:
    run_set_theme("bmj")


def run_set_journal_palette_default() -> None:
    run_set_journal_palette("default")


def run_set_journal_palette_nature() -> None:
    run_set_journal_palette("nature")


def run_set_journal_palette_science() -> None:
    run_set_journal_palette("science")


def run_set_journal_palette_cell() -> None:
    run_set_journal_palette("cell")


def run_set_journal_palette_lancet() -> None:
    run_set_journal_palette("lancet")


def run_set_journal_palette_nejm() -> None:
    run_set_journal_palette("nejm")


def run_set_journal_palette_jama() -> None:
    run_set_journal_palette("jama")


def run_set_journal_palette_bmj() -> None:
    run_set_journal_palette("bmj")


def run_set_palette_default() -> None:
    run_set_palette("default")


def run_set_palette_colorblind() -> None:
    run_set_palette("colorblind")


def run_set_palette_vibrant() -> None:
    run_set_palette("vibrant")


def run_set_palette_pastel() -> None:
    run_set_palette("pastel")


def run_set_palette_deep() -> None:
    run_set_palette("deep")


def run_set_palette_muted() -> None:
    run_set_palette("muted")


def run_figure_setting(command: str) -> None:
    """A Figure menu item on the ribbon: save the choice for the next figure.

    The macOS add-in calls this through RunPython with the control's id; the
    Windows add-in runs the same-named wrapper below through xstars.exe.
    """
    if command == "run_data_check":
        # The Data Check button shares the add-ins' run-by-id callback.
        run_data_check()
        return
    if command == "run_bca":
        # So do the BCA and Protocols buttons (1.8): no new VBA in the add-ins.
        run_bca()
        return
    if command == "run_protocols":
        run_protocols()
        return
    # The More presets menu (1.8) runs through the same callback.
    presets = {"run_ldh": run_ldh, "run_luciferase": run_luciferase,
               "run_migration": run_migration, "run_superplot": run_superplot,
               "run_survival": run_survival}
    if command in presets:
        presets[command]()
        return
    book = xw.Book.caller()
    try:
        from .figure_settings import apply_figure_setting

        config = PrismConfig.load()
        message = apply_figure_setting(command, config)
        config.save()
        book.app.status_bar = message
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def _figure_setting_wrapper(command: str):
    def run() -> None:
        run_figure_setting(command)

    run.__name__ = run.__qualname__ = command
    run.__doc__ = f"Ribbon Figure menu: {command}."
    return run


def _add_figure_setting_wrappers() -> None:
    from .figure_settings import FIGURE_COMMANDS

    for command in FIGURE_COMMANDS:
        globals()[command] = _figure_setting_wrapper(command)


_add_figure_setting_wrappers()


def run_about() -> None:
    """Ribbon About button. The macOS add-in calls this through RunPython."""
    book = xw.Book.caller()
    try:
        text = about_text()
        try:
            book.app.alert(text, title="About XSTARS", mode="info")
        except Exception:
            try:
                book.app.macro("MsgBox")(text, 64, "About XSTARS")
            except Exception:
                book.app.status_bar = text.splitlines()[0]
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_standard_curve() -> None:
    """Standard curve fitting and back-calculation tool."""
    book = xw.Book.caller()
    try:
        _run_standard_curve_impl(book)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_protocols() -> None:
    """Protocols window (1.8): import, export, copy and delete protocols."""
    book = xw.Book.caller()
    try:
        from .tools.protocols_dialog import ProtocolsDialog

        ProtocolsDialog().show()
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def run_bca() -> None:
    """BCA tool (1.8): BSA standards -> sample concentrations -> loading table."""
    book = xw.Book.caller()
    try:
        _run_standard_curve_impl(book, bca=True)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def _run_standard_curve_impl(book: Any, *, bca: bool = False) -> None:
    """Read wide-format standard data, fit curve, optionally back-calculate samples.

    Input: wide DataFrame where column headers are concentration values and
    rows are OD replicates (same format as CCK-8 / other presets).

    With *bca* (the BCA tool) the window also picks a loading protocol, the
    samples are always back-calculated and a loading table follows them.
    """

    from .tools.standard_curve import back_calculate_frame, wide_to_conc_od
    from .tools.standard_curve_dialog import StandardCurveDialog

    sel = _entry_selection_or_error(book)
    if sel is None:
        return
    sheet = sel.sheet
    handler = DataHandler()

    # Read wide-format selection (columns = concentration labels, rows = OD)
    raw = sel.options(pd.DataFrame, header=1, index=False).value
    handler.data_sha256 = _frame_fingerprint(raw)
    raw.columns = [str(c).strip() for c in raw.columns]
    handler._selection_ref = sel

    if raw.shape[1] < 2:
        raise ValueError(
            "Please select at least 2 columns.\n"
            "Column headers should be concentration values (e.g. 0, 0.1, 1, 10, 100)."
        )

    # Clean numeric data
    df_wide = raw.copy()
    for col in df_wide.columns:
        df_wide[col] = pd.to_numeric(df_wide[col], errors="coerce")
    df_wide = df_wide.dropna(how="all").reset_index(drop=True)

    # Extract flattened conc/od arrays for fitting
    conc, od = wide_to_conc_od(df_wide)

    if len(conc) < 2:
        raise ValueError("Need at least 2 valid data points for curve fitting.")

    # Group info for dialog
    group_names = list(df_wide.columns)
    group_sizes = df_wide.count().to_dict()

    # Show dialog
    if bca:
        from .tools.bca_dialog import BCADialog

        config = BCADialog(conc, od, group_names, group_sizes).show()
    else:
        config = StandardCurveDialog(conc, od, group_names, group_sizes).show()
    if config is None or config.fit_result is None:
        return
    loading = getattr(config, "loading", None) if bca else None
    table_made = False

    fit = config.fit_result

    # Output to Excel
    out_row = sel.row + sel.rows.count + 2
    out_col = sel.column

    # 1. The standard curve chart
    cfg = PrismConfig.load()
    cfg.data_sha256 = handler.data_sha256
    _set_source(cfg, sel)
    renderer_params = artifacts.standard_curve_renderer_params(conc, od, fit)
    fig = artifacts.build_standard_curve_figure(conc, od, renderer_params["fit"], cfg)
    pic_name = _next_plot_name(sheet, "XSTARS_StdCurve", book=book)
    pic = sheet.pictures.add(
        fig,
        name=pic_name,
        left=sheet.range((out_row, out_col)).left,
        top=sheet.range((out_row, out_col)).top,
        export_options=canvas_export_options(fig),
    )
    out_row = _row_after_picture(sheet, out_row, out_col, pic)
    _register_artifact_best_effort(
        book,
        sheet,
        pic,
        pic_name,
        df_wide,
        cfg,
        renderer_kind=artifacts.RendererKind.STANDARD_CURVE,
        renderer_params=renderer_params,
    )

    # 2. Parameter table
    sheet.range((out_row, out_col)).value = [["Standard Curve Results"]]
    out_row += 1

    param_data = [
        ["Method", fit.method],
        ["Equation", fit.equation_str],
        ["R²", fit.r_squared if fit.r_squared is not None else "N/A"],
    ]
    for k, v in fit.params.items():
        param_data.append([k, v])
    sheet.range((out_row, out_col)).value = param_data
    out_row += len(param_data) + 1

    # 3. Back-calculate from a second selection if requested
    range_note = ""
    if bca or config.back_calculate:
        sample_df = _select_sample_data(
            book, sheet, "BCA — Select Sample OD" if bca else "Standard Curve — Select Sample Data"
        )
        if sample_df is not None:
            calculation = back_calculate_frame(fit, sample_df)
            out_row = _write_transformed_data(
                sheet,
                out_row,
                out_col,
                calculation.shown,
                "Back-Calculated Concentrations",
            )
            range_note = calculation.note(statistics=False)
            if loading is not None:
                from .tools.protein_loading import loading_table

                table = loading_table(fit, sample_df, loading.settings)
                for block in _application_analysis.loading_blocks(loading, table):
                    width = max(len(line) for line in block)
                    sheet.range((out_row, out_col)).value = [
                        [*line, *[None] * (width - len(line))] for line in block
                    ]
                    out_row += len(block) + 1
                table_made = True

    r2_str = f", R²={fit.r_squared:.4f}" if fit.r_squared else ""
    tool = "BCA loading table made" if table_made else "Standard curve fitted"
    book.app.status_bar = f"XSTARS: {tool} ({fit.method}{r2_str})" + (
        f" | {range_note}" if range_note else ""
    )


_A1_RANGE_RE = re.compile(
    r"^\$?[A-Za-z]{1,3}\$?[1-9]\d*(?::\$?[A-Za-z]{1,3}\$?[1-9]\d*)?$"
)


@contextmanager
def _silenced_stderr_fd():
    """Silence process stderr (fd 2) for the duration of the block.

    macOS Tcl/Tk emits harmless C-level keyboard noise (e.g. "TSM
    AdjustCapsLockLEDForKeyTransitionHandling ...") to stderr while Tk
    dialogs are used. xlwings captures process stderr into its run log and
    shows it as a run failure whenever it is non-empty, so a successful run
    would still pop a misleading error dialog (DC2 finding N-1). Real
    dialog failures are handled in-process via ``_show_error`` instead.
    """
    saved_fd = os.dup(2)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, 2)
        yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        os.close(devnull_fd)


def _ensure_export_extension(path: str, ext: str) -> str:
    """Append *ext* when the export path has no extension.

    Matplotlib infers the output format from the final file suffix, and the
    export writes through a NamedTemporaryFile next to the destination; a
    bare path would surface a cryptic "Format '<random-token>' is not
    supported" error instead (DC2 finding B-4). A path that already carries
    an extension is left untouched: the suffix, not the dialog combo, is
    what matplotlib obeys.
    """
    from pathlib import Path

    if not Path(path).suffix:
        return path + ext
    return path


def _prompt_range_macos(book: Any, sheet, title: str, message: str, parent_root=None):
    """Prompt for an active-sheet A1 range without using Excel COM APIs."""
    root = None
    try:
        import tkinter as tk
        from tkinter import messagebox, simpledialog

        with _silenced_stderr_fd():
            root = parent_root if parent_root is not None else tk.Tk()
            if parent_root is None:
                root.withdraw()
            try:
                root.attributes("-topmost", True)
            except Exception as exc:
                _ARTIFACT_LOGGER.debug("Tk topmost hint unavailable: %s", exc)

            while True:
                address = simpledialog.askstring(
                    title, message,
                    parent=root,
                )
                if address is None:
                    return None
                address = address.strip()
                if not _A1_RANGE_RE.fullmatch(address):
                    messagebox.showerror(
                        "Invalid Range",
                        "Enter an A1-style range on the active sheet, for example "
                        "A1:C6. Cross-sheet references and named ranges are not supported.",
                        parent=root,
                    )
                    continue

                try:
                    rng = sheet.range(address)
                    raw = rng.options(pd.DataFrame, header=1, index=False).value
                    if not _range_has_data(rng, raw):
                        raise ValueError("Select more than one row with nonempty data and headers.")
                    raw.columns = [str(c).strip() for c in raw.columns]
                    return rng, raw
                except Exception as exc:
                    _ARTIFACT_LOGGER.info(
                        "Invalid macOS range %r: %s", address, exc
                    )
                    messagebox.showerror(
                        "Invalid Range",
                        "That range could not be read from the active sheet. "
                        "Check the A1 address and try again.",
                        parent=root,
                    )
    except Exception as exc:
        _ARTIFACT_LOGGER.warning("macOS range dialog failed: %s", exc)
        _show_error(
            book,
            "Could not open the range dialog. Please check your Python "
            "tkinter installation and try again.",
            parent_root=parent_root,
        )
        return None
    finally:
        if parent_root is not None:
            parent_root.grab_set()
            parent_root.lift()
        if root is not None and parent_root is None:
            try:
                root.destroy()
            except Exception as exc:
                _ARTIFACT_LOGGER.debug("Tk range dialog cleanup failed: %s", exc)


def _select_sample_data_macos(
    book: Any, sheet, title: str = "Standard Curve — Select Sample Data"
) -> pd.DataFrame | None:
    picked = _prompt_range_macos(
        book, sheet, title,
        "Enter the sample OD data range on the active sheet "
        "(with headers), for example A1:C6:",
    )
    if picked is None:
        return None
    _rng, raw = picked
    fingerprint = _frame_fingerprint(raw)
    for col in raw.columns:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    samples = raw.dropna(how="all").reset_index(drop=True)
    samples.attrs[_FINGERPRINT_ATTR] = fingerprint
    samples.attrs[_SOURCE_ATTR] = _selection_source(_rng)
    return samples


def _select_sample_data(
    book: Any, sheet, title: str = "Standard Curve — Select Sample Data"
) -> pd.DataFrame | None:
    """Prompt user for sample OD data and return a cleaned wide DataFrame."""
    if sys.platform == "darwin":
        return _select_sample_data_macos(book, sheet, title)

    try:
        # Type=8 returns a Range object; user can select with mouse
        result = book.app.api.InputBox(
            "Select the sample OD data range (with headers):",
            title,
            Type=8,
        )
    except Exception:
        # User clicked Cancel (InputBox raises on cancel with Type=8)
        return None

    if result is None:
        return None

    try:
        rng = sheet.range(result.Address)
        raw = rng.options(pd.DataFrame, header=1, index=False).value
        fingerprint = _frame_fingerprint(raw)
        raw.columns = [str(c).strip() for c in raw.columns]
        for col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
        samples = raw.dropna(how="all").reset_index(drop=True)
        samples.attrs[_FINGERPRINT_ATTR] = fingerprint
        samples.attrs[_SOURCE_ATTR] = _selection_source(rng)
        return samples
    except Exception:
        return None


def run_data_check() -> None:
    """Data Check tool: look over the selected table for repeated groups or values."""
    book = xw.Book.caller()
    try:
        _run_data_check_impl(book)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def _run_data_check_impl(book: Any) -> None:
    """Report only: nothing is written to the sheet and no statistics are run."""
    raw_frames: dict[int, pd.DataFrame] = {}
    sel = _read_valid_selection(book)
    if sel is None:
        sel = _prompt_data_range(book, book.sheets.active, "XSTARS Data Check",
                                 "Select data with headers (A1:C6):", raw_frames=raw_frames)
    if sel is None:
        return
    handler = DataHandler()
    _labels, df_wide = _read_selection_auto(handler, book, selection=sel,
                                            raw=raw_frames.pop(id(sel), None))
    handler.validate(df_wide)
    findings = integrity.check_frame(df_wide)
    book.app.status_bar = f"XSTARS: {integrity.summary(findings)}"
    _show_message(book, integrity.report(findings),
                  warning=any(f.level == integrity.WARNING for f in findings))


def _show_message(book: Any, text: str, *, warning: bool = False) -> None:
    """A plain message box (Tk, or Excel's own when Tk is unavailable)."""
    root = None
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception as exc:
            _ARTIFACT_LOGGER.debug("Tk topmost hint unavailable: %s", exc)
        show = messagebox.showwarning if warning else messagebox.showinfo
        show("XSTARS Data Check", text, parent=root)
    except Exception:
        try:
            book.app.macro("MsgBox")(text, 48 if warning else 64, "XSTARS Data Check")
        except Exception as exc:
            _ARTIFACT_LOGGER.debug("Message box unavailable: %s", exc)
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception as exc:
                _ARTIFACT_LOGGER.debug("Tk root cleanup failed: %s", exc)


def run_transform_only() -> None:
    """Transform Data (Transform Only before 1.8): a preset's processing, or
    long ↔ wide, written back under the selection. The command keeps its old
    name so the add-ins' VBA and the WPS add-in do not change."""
    book = xw.Book.caller()
    try:
        _run_transform_only_impl(book)
    except _USER_ERRORS as exc:
        _show_error(book, str(exc))
    except Exception:
        _show_error(book, traceback.format_exc(), is_unexpected=True)


def _run_transform_only_impl(book: Any) -> None:
    """Apply preset transform and write processed data only (no stats/plot)."""
    sel = _entry_selection_or_error(book)
    if sel is None:
        return
    sheet = sel.sheet
    handler = DataHandler()
    raw = cast(pd.DataFrame, sel.options(pd.DataFrame, header=1, index=False).value)
    table = _table_cells(raw)
    # A table only a reshape can read (two columns with one name, say)
    # still opens the window; the presets complain if they are chosen.
    unreadable: Exception | None = None
    try:
        wb_labels, df_wide = _read_selection_auto(handler, book, raw=raw.copy())
    except (TypeError, ValueError) as exc:
        unreadable, wb_labels, df_wide = exc, None, pd.DataFrame()

    groups = handler.group_names(df_wide)
    sizes = handler.group_sizes(df_wide)

    # Pre-configure dialog
    base_config = PrismConfig.load()
    if not base_config.preset_control_group and groups:
        base_config.preset_control_group = _application_analysis.guess_preset_control(
                base_config.experiment_preset, groups)
    if wb_labels is not None:
        base_config.preset_has_reference = True

    dialog = TransformOnlyDialog(groups, sizes, base_config=base_config, table=table)
    config = dialog.show()
    if config is None:
        return

    include_stats = getattr(config, "_include_stats", False)

    sel = book.selection
    start_row = sel.row + sel.rows.count + 2
    start_col = sel.column

    choice = getattr(config, "_reshape", None)
    if choice is not None:  # long ↔ wide (from 1.8)
        from .tools import reshape

        reshaped = reshape.reshape(table, choice)
        sheet.range((start_row, start_col)).value = [[reshape.title(choice)]]
        sheet.range((start_row + 1, start_col)).value = reshaped
        shape = "wide" if choice.mode == reshape.LONG_TO_WIDE else "long"
        book.app.status_bar = (
            f"XSTARS: Transform data — {shape} table written "
            f"({len(reshaped) - 1} rows × {len(reshaped[0])} columns)"
        )
        return
    if unreadable is not None:
        raise ValueError(f"The selection cannot be read as groups: {unreadable}")
    handler.validate(df_wide)

    preset_type = config.experiment_preset

    # Labeled modes
    if _application_analysis.uses_labeled_rows(wb_labels, config):
        if preset_type == ExperimentPreset.WB:
            from .presets.wb import WBPreset

            preset_cls = WBPreset
        else:
            from .presets.qpcr import QPCRPreset

            preset_cls = QPCRPreset

        preset = cast(Any, preset_cls())
        options = _build_preset_options(config)
        target_dfs = preset.transform_labeled(wb_labels, df_wide, options)

        current_row = start_row
        for target_name, fold_df in target_dfs:
            title = f"Processed Data — {target_name}"
            if preset_type is ExperimentPreset.QPCR:
                title += _application_analysis.PROCESSED_DATA_SUFFIX
            current_row = _write_transformed_data(
                sheet, current_row, start_col, fold_df, title
            )

            if include_stats:
                engine = StatsEngine(config)
                stats_result = engine.analyze(
                    _application_analysis.stats_input_frame(fold_df, config)
                )
                stats_df = stats_result.to_dataframe()
                if preset_type is ExperimentPreset.QPCR:
                    stats_df = _application_analysis.qpcr_stats_table(stats_df)
                dest = sheet.range((current_row, start_col))
                dest.value = [[f"Statistics — {target_name}"]]
                current_row += 1
                dest = sheet.range((current_row, start_col))
                dest.value = [stats_df.columns.tolist()] + stats_df.values.tolist()
                current_row += len(stats_df) + 2
                current_row = _write_stats_summary(
                    sheet, current_row, start_col, stats_result
                )
        count = len(target_dfs)
        book.app.status_bar = f"XSTARS: Transform data — {count} target(s) processed"
        return

    # Single-target mode
    df_wide, _preset, config = _application_analysis.transform_dataframe(df_wide, config)

    title = "Processed Data" + _application_analysis.processed_data_suffix(config)
    current_row = _write_transformed_data(sheet, start_row, start_col, df_wide, title)
    if include_stats:
        engine = StatsEngine(config)
        stats_result = engine.analyze(
            _application_analysis.stats_input_frame(df_wide, config)
        )
        stats_df = stats_result.to_dataframe()
        if config.experiment_preset is ExperimentPreset.QPCR:
            stats_df = _application_analysis.qpcr_stats_table(stats_df)
        dest = sheet.range((current_row, start_col))
        dest.value = [stats_df.columns.tolist()] + stats_df.values.tolist()
        current_row += len(stats_df) + 2
        current_row = _write_stats_summary(sheet, current_row, start_col, stats_result)
    book.app.status_bar = "XSTARS: Transform data — data written"
