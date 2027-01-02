"""XSTARS as an MCP server: statistics and figures an AI agent can call.

Run it with ``xstars mcp`` (stdio). It needs the optional ``mcp`` package::

    pip install "xstars[mcp]"

Every tool goes through the public API (``xstars.api``), so an agent gets
the numbers the Excel and WPS add-ins give for the same table and settings.
The server runs on the user's computer, reads only the files it is pointed
at, writes only the figure files it is asked to save, and never goes online.
On Windows and Mac it also has tools for the workbook open in Excel
(``mcp_excel``); ``--mode`` chooses which tools are offered.
Set-up and tool reference: ``docs/mcp.md``.
"""

from __future__ import annotations

import contextlib
import csv
import functools
import io
import json
import math
import os
import re
import sys
import threading
import uuid
import zipfile
from collections import OrderedDict
from dataclasses import asdict, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Literal

try:
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "The XSTARS MCP server needs the 'mcp' package (Python 3.11 or newer): "
        'pip install "xstars[mcp]"'
    ) from exc

from . import api
from .config import (
    AnnotationFormat,
    ChartType,
    ComparisonMode,
    CountReadout,
    DataType,
    DoseFigure,
    ErrorBarType,
    FigureSize,
    FigureStyle,
    GroupedStats,
    JournalPalette,
    PostHoc,
    PrismConfig,
    StatsMethod,
    ViabilityReadout,
    WBNormalize,
)
from .methods_text import methods_paragraph, significance_legend

Preset = Literal[
    "none", "wb", "qpcr", "cck8", "elisa", "ldh", "luciferase", "migration",
    "superplot", "survival",
]
Cell = str | float | int | bool | None
Table = list[list[Cell]] | str

FIGURE_SUFFIXES = (".png", ".svg", ".pdf", ".tif", ".tiff", ".jpg", ".jpeg")
TABLE_SUFFIXES = (".xlsx", ".xlsm", ".csv", ".tsv")
PREVIEW_DPI = 110
MAX_PREVIEWS = 6
MAX_STORED = 32

# Settings that change only how a figure looks; `redraw` takes these and no
# others, so the statistics of a stored analysis can never change.
LOOK_OPTIONS = (
    "chart_type", "error_bar", "title", "x_label", "y_label", "figure_style",
    "figure_size", "frame", "journal_palette", "show_ns", "bracket_feet",
    "annotation_format", "hidden_comparisons", "show_points", "cluster_letters",
)
STATISTICS_OPTIONS = (
    "paired", "stats_method", "data_type", "posthoc", "comparisons", "control_group", "alpha",
    "grouped_chart", "grouped_stats", "swap_factors",
)
PRESET_OPTIONS = (
    "preset_control_group", "preset_has_reference", "preset_reference_protein",
    "preset_reference_gene", "preset_input_format", "preset_blank_group", "preset_readout",
    "preset_dose_figure", "preset_fit_ic50", "preset_elisa_fit_method", "preset_wb_matched",
    "preset_wb_normalize",
    "preset_max_group", "preset_count_readout",
    "survival_test", "survival_event_code", "survival_censor_code", "survival_time_unit",
    "survival_pairwise", "survival_ci_band", "survival_median_line",
    "preset_aggregate_by_sample",
    "preset_tech_aggregate", "preset_superplot_test", "preset_superplot_bars",
    "preset_group_column", "preset_bio_column", "preset_tech_column", "preset_value_column",
)
# Recorded by the server from the file it reads; an agent does not set them.
SOURCE_OPTIONS = ("source_workbook", "source_sheet", "source_range")

_INTRO = """\
XSTARS runs wet-lab statistics and draws publication figures (Western blot, qPCR, CCK-8, ELISA, \
SuperPlot, survival, or any table of groups). The numbers are the ones the XSTARS Excel/WPS add-in gives for the same \
table and settings.
"""

_HOW_FILE = """\
2. `analyze` takes the table (pasted rows, or an .xlsx/.csv file with sheet and range) and returns \
the test, all comparisons, group sizes, a Methods paragraph and a figure legend line. Give \
`figure_path` to save the figure; the saved file carries the data fingerprint and where the data came from. \
It never touches an open workbook.
"""

_HOW_EXCEL = """\
2. `excel_analyze` reads the table from the workbook open in Excel, writes the figure and the \
statistics tables under it like the XSTARS ribbon button, and returns the same results. \
`excel_workbooks` shows what is open and selected; `excel_read` shows the cells, so you can check \
the layout and range first. It never overwrites cells and does not save the workbook: say where \
the results are.
"""

_HOW_BOTH = """\
2. Two ways to analyse, the user's choice, with the same numbers:
   - In Excel: `excel_analyze` reads the table from the workbook open in Excel and writes the figure \
and the statistics tables under it, like the XSTARS ribbon button. Use it when the user speaks of \
Excel, the open workbook or their selection, or wants the results in the workbook. \
`excel_workbooks` shows what is open and selected; `excel_read` shows the cells, so you can check \
the layout and range first. It never overwrites cells and does not save the workbook: say where \
the results are.
   - From a file or pasted rows: `analyze` returns the results and, with `figure_path`, saves the \
figure. It never touches an open workbook. Use it when the user pastes a table or names a file.
   When it is not clear which they want, ask.
"""

_HOW_REST = """\
3. `redraw` changes only the look of a stored analysis (chart type, labels, palette, size ...) \
without recomputing anything.{redraw_note}
4. `{check}` flags groups or values that look entered twice. `read_figure`, `verify_figure` and \
`find_source` trace a saved XSTARS figure back to the workbook its data is in.
"""

# Frozen C-arm statistical rules for v1.9.0. Tool steps stay outside this block.
# B-arm rules rewrite these sentences without tool names; they are not stored here.
_RULES = """\
Rules for reporting statistics correctly:
- If the analysis is within the supported scope listed by list_presets, XSTARS must compute it. \
Do not compute those P values yourself, and do not re-run those tests with other tools to check \
or replace them.
- If the analysis is outside that scope, first say that XSTARS does not support it. After that \
statement, a Python calculation is allowed only when it is labeled as not an XSTARS calculation.
- n is the number of independent biological replicates (animals, independent experiments, \
separate cultures). Cells, fields, wells or technical repeats of one sample are not n: average them \
first. If you cannot tell what the rows are, ask the user before analysing.
- Analyse all groups of one experiment in one call. Never split them into several \
two-group calls: that is repeated t-testing without correction.
- Leave stats_method and posthoc on auto unless the user planned a different test before seeing \
the data, or a warning about the spread of the groups names one. Never switch tests after seeing \
P values. A test you set is marked "User" in the result.
- paired is true only when the same subject, batch or experiment day appears in every group being \
compared (each row is one matched set). If the design is unclear, ask. For a Western blot whose \
rows are independent experiments, set preset_wb_matched true instead of paired.
- comparisons chooses which pairs are tested. auto compares every group with the control when a \
control is recognised, otherwise every pair. vs_control compares each group with the control only. \
all_pairs compares every pair. There is no uncorrected option for 3 or more groups.
- posthoc is the correction used after an omnibus test with 3 or more groups. auto follows the \
method and the comparison set: Dunnett or Dunnett T3 when only the control comparisons are made, \
Tukey or Games-Howell for all pairs, Dunn after a rank test, and Holm after paired \
repeated-measures tests. The correction family is the set of comparisons actually made. \
Control-only comparisons are corrected for those k-1 comparisons, not for every pair.
- Report what the result says: the test name, the exact P values, n per group and any warnings. \
Pass on every warning to the user; do not hide them.
- Use the Methods paragraph and legend line as given, or keep their facts if you reword them.
- When the answer reports XSTARS P values, copy analysis_id and fingerprint from that XSTARS \
result, and copy each P value from the same result. Do not replace them with a recalculation. \
analysis_id is kept only while this server process runs; fingerprint plus the original table is \
the check across processes. A Python result for an analysis XSTARS does not support must not \
carry an XSTARS analysis_id.
"""

# What the server offers: tables from files and pasted rows, the workbook open
# in Excel, or both. "Excel" tools need Excel for Windows or Mac (mcp_excel).
Mode = Literal["file", "excel", "both"]


def _instructions(mode: Mode) -> str:
    how = {"file": _HOW_FILE, "excel": _HOW_EXCEL, "both": _HOW_BOTH}[mode]
    rest = _HOW_REST.format(
        check={"file": "data_check", "excel": "excel_data_check",
               "both": "data_check` / `excel_data_check"}[mode],
        redraw_note="" if mode == "file" else
        " It shows or saves the new figure; the picture in the workbook stays as it is.",
    )
    return (
        f"{_INTRO}\nHow to work:\n1. `list_presets` shows the table layout each preset expects, "
        f"the supported and unsupported analysis boundaries, and every setting with its allowed "
        f"values.\n{how}{rest}\n{_RULES}"
    )


server = MCPServer(
    "xstars",
    title="XSTARS",
    description="Wet-lab statistics and publication figures with a record of how they were made.",
    instructions=_instructions("file"),
    website_url="https://github.com/Frankkk1912/xstars",
    version=api.version(),
)

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITES_FILES = ToolAnnotations(read_only_hint=False, destructive_hint=False,
                               idempotent_hint=True, open_world_hint=False)
# Each call adds a figure and tables to the workbook; nothing there is replaced.
WRITES_WORKBOOK = ToolAnnotations(read_only_hint=False, destructive_hint=False,
                                  idempotent_hint=False, open_world_hint=False)

_LOCK = threading.RLock()  # matplotlib is not thread-safe
_STORE: OrderedDict[str, dict[str, Any]] = OrderedDict()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tool(func):
    """Run a tool body with stdout kept off the protocol stream and plain errors."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with _LOCK, contextlib.redirect_stdout(sys.stderr):
            try:
                return func(*args, **kwargs)
            except ToolError:
                raise
            except (ValueError, TypeError, KeyError, OSError) as exc:
                message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
                raise ToolError(str(message)) from exc

    return wrapper


def _clean(value: Any) -> Any:
    """JSON-safe: NaN and infinities become None, numpy scalars plain numbers."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, (str, bytes)):
        try:
            value = item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _path(text: str, what: str) -> Path:
    if not text or not str(text).strip():
        raise ToolError(f"Give the {what} path.")
    path = Path(os.path.expandvars(str(text).strip())).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path)


def _parse_text_table(text: str) -> list[list[Any]]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not lines.strip():
        return []
    if "\t" in lines:
        rows = [line.split("\t") for line in lines.split("\n")]
    else:
        rows = list(csv.reader(io.StringIO(lines)))
    return [[cell.strip() for cell in row] for row in rows]


# xlsx reading keeps the saved cell values (numbers stay numbers), using the
# same stdlib reader as Verify figure so a figure saved here verifies there.
def _xlsx_sheets(path: Path) -> list[tuple[str, dict[tuple[int, int], Any]]]:
    from . import verify as v

    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ToolError(f"Cannot read {path}: not an .xlsx workbook ({exc}).") from exc
    with archive:
        try:
            workbook = v._parse_xml(archive.read("xl/workbook.xml"))
            relations = v._parse_xml(archive.read("xl/_rels/workbook.xml.rels"))
        except KeyError as exc:
            raise ToolError(f"Cannot read {path}: not an .xlsx workbook.") from exc
        targets = {node.get("Id"): node.get("Target", "")
                   for node in relations.findall(f"{v._PKG_REL_NS}Relationship")}
        properties = workbook.find(f"{v._NS}workbookPr")
        date1904 = properties is not None and properties.get("date1904") in ("1", "true")
        strings = v._shared_strings(archive)
        date_styles = v._date_styles(archive)
        sheets = []
        for node in workbook.findall(f"{v._NS}sheets/{v._NS}sheet"):
            target = targets.get(node.get(f"{v._REL_NS}id"), "")
            part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            try:
                data = archive.read(part)
            except KeyError:
                continue
            cells: dict[tuple[int, int], Any] = {}
            root = v._parse_xml(data)
            row_index = -1
            for row in root.iterfind(f"{v._NS}sheetData/{v._NS}row"):
                try:
                    row_index = int(row.get("r", "")) - 1
                except ValueError:
                    row_index += 1
                column_index = -1
                for cell in row.iterfind(f"{v._NS}c"):
                    reference = v._CELL_REF_RE.fullmatch(cell.get("r", ""))
                    column_index = (v._column_index(reference.group(1)) if reference
                                    else column_index + 1)
                    value = v._cell_value(cell, strings, date_styles, date1904)
                    if value is not None and value != "":
                        cells[(row_index, column_index)] = value
            sheets.append((node.get("name", ""), cells))
    return sheets


def _read_file_table(file: str, sheet: str | None, cell_range: str | None
                     ) -> tuple[list[list[Any]], dict[str, str]]:
    from . import verify as v

    path = _path(file, "table file")
    if not path.is_file():
        raise ToolError(f"No such file: {path}")
    suffix = path.suffix.lower()
    if suffix not in TABLE_SUFFIXES:
        raise ToolError(f"Use an .xlsx, .xlsm, .csv or .tsv file; got {path.name}. "
                        "Save an .xls workbook as .xlsx first.")
    if suffix in (".csv", ".tsv"):
        with open(path, newline="", encoding="utf-8-sig") as handle:
            raw = list(csv.reader(handle, delimiter="\t" if suffix == ".tsv" else ","))
        sheets = [("", {(r, c): value for r, row in enumerate(raw)
                        for c, value in enumerate(row) if value.strip()})]
    else:
        sheets = _xlsx_sheets(path)
    if not sheets:
        raise ToolError(f"{path.name} has no worksheets.")
    if sheet:
        named = [item for item in sheets if item[0] == sheet]
        if not named:
            names = ", ".join(repr(name) for name, _ in sheets)
            raise ToolError(f"No sheet {sheet!r} in {path.name}. Sheets: {names}.")
        name, cells = named[0]
    else:
        name, cells = sheets[0]
    if cell_range:
        box = v._parse_range(cell_range)
        if box is None:
            raise ToolError(f"Range {cell_range!r} is not an A1 range like 'B2:E9'.")
    else:
        if not cells:
            raise ToolError(f"Sheet {name!r} of {path.name} is empty.")
        rows_used = [r for r, _ in cells]
        columns_used = [c for _, c in cells]
        box = (min(rows_used), min(columns_used), max(rows_used), max(columns_used))
    r0, c0, r1, c1 = box
    rows = [[cells.get((r, c)) for c in range(c0, c1 + 1)] for r in range(r0, r1 + 1)]
    while rows and all(value is None for value in rows[-1]):
        rows.pop()
    source = {"source_workbook": path.name, "source_sheet": name,
              "source_range": v._a1(r0, c0, r1, c1)}
    if suffix in (".csv", ".tsv"):
        source["source_sheet"] = ""
    return rows, source


def _load_table(table: Table | None, file: str | None, sheet: str | None,
                cell_range: str | None, what: str = "table"
                ) -> tuple[list[list[Any]], dict[str, str]]:
    if table is not None and file:
        raise ToolError(f"Give the {what} either as rows or as a file, not both.")
    if file:
        rows, source = _read_file_table(file, sheet, cell_range)
    elif isinstance(table, str):
        rows, source = _parse_text_table(table), {}
    elif table is not None:
        rows, source = [list(row) for row in table], {}
    else:
        raise ToolError(f"Give the {what}: rows (header row first) or a file with sheet and range.")
    if len(rows) < 2 or not any(cell not in (None, "") for cell in rows[0]):
        raise ToolError(f"The {what} needs a header row of group names and rows of values below it.")
    return rows, source


def _remember(record: dict[str, Any]) -> str:
    analysis_id = uuid.uuid4().hex[:12]
    _STORE[analysis_id] = record
    while len(_STORE) > MAX_STORED:
        _STORE.popitem(last=False)
    return analysis_id


def _recall(analysis_id: str) -> dict[str, Any]:
    record = _STORE.get(str(analysis_id).strip())
    if record is None:
        raise ToolError(
            f"No stored analysis {analysis_id!r}. Analyses are kept while the server runs "
            f"(the last {MAX_STORED}); run analyze again."
        )
    _STORE.move_to_end(str(analysis_id).strip())
    return record


def _slug(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_") or "target"


def _figure_target(base: Path, suffix_name: str) -> Path:
    return base.with_name(f"{base.stem}_{_slug(suffix_name)}{base.suffix}") if suffix_name else base


def _check_figure_path(figure_path: str) -> Path:
    path = _path(figure_path, "figure")
    if path.suffix.lower() not in FIGURE_SUFFIXES:
        raise ToolError(f"Save figures as {', '.join(FIGURE_SUFFIXES)}; got {path.name}.")
    if not path.parent.is_dir():
        raise ToolError(f"Folder does not exist: {path.parent}")
    return path


def _save(figure: Any, path: Path, overwrite: bool, dpi: int) -> str:
    if path.exists() and not overwrite:
        raise ToolError(f"{path} exists. Pass overwrite: true to replace it, or pick another name.")
    api.save_figure(figure, str(path), dpi=dpi)
    return str(path)


def _preview(figure: Any) -> ImageContent:
    import base64

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=PREVIEW_DPI)
    return ImageContent(type="image", data=base64.b64encode(buffer.getvalue()).decode("ascii"),
                        mime_type="image/png")


def _close(figure: Any) -> None:
    import matplotlib.pyplot as plt

    with contextlib.suppress(Exception):
        plt.close(figure)


def _result(payload: dict[str, Any], images: list[ImageContent]) -> CallToolResult:
    payload = _clean(payload)
    text = TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, indent=1))
    return CallToolResult(content=[text, *images[:MAX_PREVIEWS]], structured_content=payload)


def _describe(values: Any, **names: str) -> dict[str, Any]:
    values = values.dropna().astype(float)
    n = int(values.size)
    sd = float(values.std(ddof=1)) if n > 1 else float("nan")
    return {**names, "n": n, "mean": float(values.mean()) if n else None,
            "sd": sd, "sem": sd / math.sqrt(n) if n > 1 else None}


def _comparison(pair: Any) -> dict[str, Any]:
    return {"group_a": pair.group_a, "group_b": pair.group_b, "test": pair.test_name,
            "statistic": pair.statistic, "p_value": pair.p_value, "significance": pair.stars}


def _grouped_payload(grouped: Any) -> dict[str, Any]:
    """A grouped chart's statistics: the ANOVA table and the comparisons in each cluster."""
    def effect(row: Any) -> dict[str, Any]:
        return {"source": row.source, "ss": row.ss, "df": row.df, "ms": row.ms, "f": row.f,
                "p_value": row.p, "partial_eta_squared": row.partial_eta2}

    payload: dict[str, Any] = {
        "analysis": grouped.mode,
        "cluster_factor": grouped.cluster_factor,
        "series_factor": grouped.series_factor,
        "clusters": list(grouped.clusters),
        "series": list(grouped.series),
        "within_clusters": [
            {"cluster": item.name, **({"test": item.method} if item.method else {}),
             "comparisons": [_comparison(pair) for pair in item.pairs],
             "letters": dict(item.letters)}
            for item in grouped.within
        ],
    }
    if grouped.mode == "two_way":
        payload["anova"] = [effect(row) for row in grouped.effects]
        if grouped.residual is not None:
            payload["anova"].append(effect(grouped.residual))
        payload["between_clusters"] = {
            "comparisons": [_comparison(pair) for pair in grouped.between],
            "letters": dict(grouped.between_letters),
        }
    return payload


def _has_letters(stats: Any) -> bool:
    grouped = getattr(stats, "grouped", None)
    if grouped is not None:
        return any(item.letters for item in grouped.within)
    return bool(stats.letters)


def _survival_payload(analysis: api.Analysis) -> dict[str, Any]:
    stats = analysis.stats
    groups = []
    for curve in stats.curves:
        groups.append({
            "name": curve.group,
            "n": curve.n,
            "events": curve.events,
            "censored": curve.censored,
            "median": curve.median,
            "median_95ci": [curve.median_low, curve.median_high],
        })
    payload: dict[str, Any] = {
        "name": analysis.name,
        "test": stats.method,
        "chosen_by": stats.selection,
        "decision_path": stats.decision_path,
        "survival_test": stats.test,
        "chi_square": stats.chi_square,
        "df": stats.df,
        "p_value": stats.p_value,
        "groups": groups,
        "comparisons": [_comparison(pair) for pair in stats.pairs],
        "summary": analysis.summary,
        "processed_data": {
            "columns": [str(column) for column in analysis.data.columns],
            "rows": [[None if (isinstance(v, float) and math.isnan(v)) else v for v in row]
                     for row in analysis.data.astype(object).itertuples(index=False, name=None)],
        },
        "notes": list(stats.notes),
    }
    if stats.omnibus_test:
        payload["omnibus"] = {
            "test": stats.omnibus_test, "statistic": stats.omnibus_statistic,
            "df": list(stats.omnibus_df) if stats.omnibus_df else None,
            "p_value": stats.omnibus_p,
        }
    if stats.hazard_ratios is not None:
        payload["hazard_ratios"] = dict(stats.hazard_ratios)
    return payload


def _stats_payload(analysis: api.Analysis) -> dict[str, Any]:
    stats = analysis.stats
    if getattr(stats, "test", None) in {"logrank", "gehan_breslow_wilcoxon"}:
        return _survival_payload(analysis)
    data = analysis.data
    grouped = getattr(stats, "grouped", None)
    if grouped is not None:
        from .two_way import cluster_frames

        groups = [
            _describe(frame[name], cluster=cluster, name=name)
            for cluster, frame in cluster_frames(data) for name in grouped.series
        ]
    else:
        groups = [_describe(data[column], name=str(column)) for column in data.columns]
    omnibus = None
    if stats.omnibus_test:
        omnibus = {"test": stats.omnibus_test, "statistic": stats.omnibus_statistic,
                   "df": list(stats.omnibus_df) if stats.omnibus_df else None,
                   "p_value": stats.omnibus_p}
    payload = {
        "name": analysis.name,
        "test": stats.method,
        "chosen_by": stats.selection,
        "decision_path": stats.decision_path,
        "data_type": stats.data_type,
        "control_group": stats.control_group,
        "omnibus": omnibus,
        "comparisons": [_comparison(pair) for pair in stats.pairs],
        "groups": groups,
        "summary": analysis.summary,
        "processed_data": {
            "columns": [str(column) for column in data.columns],
            "rows": [[None if (isinstance(v, float) and math.isnan(v)) else v for v in row]
                     for row in data.astype(object).itertuples(index=False, name=None)],
        },
    }
    if stats.selection == "User" and stats.auto_method and stats.auto_method != stats.method:
        payload["auto_would_run"] = stats.auto_method
    if stats.paired_rows:
        payload["paired_rows"] = stats.paired_rows
    if stats.paired_rows or stats.excluded_rows:  # clusters may keep different numbers
        payload["excluded_rows"] = stats.excluded_rows
    if grouped is not None:
        # A comparison belongs to a cluster, so `comparisons` stays empty.
        payload["grouped"] = _grouped_payload(grouped)
    elif stats.letters:
        payload["letters"] = dict(stats.letters)
    return payload


# What the cautions of xstars.stats_engine are called in `settings`. They look at
# the design and the spread, not at P values, so acting on one is not picking a test
# by its result.
_CAUTION_SETTINGS = (
    "The warning about the design or the spread depends on the design and the spread of the data, not on the "
    "P values. Check the design with the user where it is unclear. In `settings`: `paired: true` "
    "is Paired, `preset: \"wb\"` with `preset_wb_matched: true` is One experiment per row "
    "(ratios already divided by their own control can be used as they are), and "
    "`stats_method: \"welch\"` is Welch's test. Say in the report which one was used and why."
)


def _warnings(result: api.Result, options: dict[str, Any], findings: list[Any],
              reference: str) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    notes: list[str] = []
    first = result.analyses[0]
    advice = False
    for analysis in result.analyses:
        label = f"{analysis.name}: " if analysis.name else ""
        stats = analysis.stats
        if stats.selection == "User":
            auto = f" Auto would run {stats.auto_method}." if stats.auto_method != stats.method else ""
            warnings.append(
                f"{label}The test was set by hand ({stats.method}), not chosen by Auto.{auto} "
                "Only keep it if it was planned before the data were seen, or if a warning about "
                "the spread of the groups led to it."
            )
        if stats.excluded_rows:
            warnings.append(f"{label}{stats.excluded_rows} paired row(s) with a missing value "
                            "were left out.")
        warnings += [f"{label}{text}" for text in stats.cautions]
        if stats.cautions:
            advice = True
    if advice:
        notes.append(_CAUTION_SETTINGS)
    for finding in findings:
        if getattr(finding, "level", "warning") == "warning":
            warnings.append(
                f"Data check: {finding.text} Values like these often come from a copy-paste "
                "slip; ask the user to confirm the table before reporting."
            )
    settings = first.settings
    if result.preset not in {"none", "survival"} and "preset_control_group" not in options:
        notes.append(f"Control group taken as {settings.preset_control_group!r} from the group "
                     "names; set preset_control_group if that is wrong.")
    if result.preset == "ldh" and "preset_max_group" not in options:
        maximum = settings.preset_max_group
        notes.append(f"Maximum release taken as {maximum!r} from the group names." if maximum
                     else "No maximum release column recognised; set preset_max_group.")
    if result.preset == "cck8" and "preset_blank_group" not in options:
        blank = settings.preset_blank_group
        notes.append(f"Blank taken as {blank!r} from the group names." if blank else
                     "No blank column recognised: values were not blank-corrected. Set "
                     "preset_blank_group if the table has one.")
    if reference:
        notes.append(f"Reference ({'gene' if result.preset == 'qpcr' else 'protein'}): "
                     f"{reference}.")
    stats = first.stats
    if (stats.control_group and "comparisons" not in options
            and "control_group" not in options and result.preset == "none"):
        notes.append(f"Each group was compared with {stats.control_group!r}, recognised as the "
                     "control by its name. Set comparisons to 'all_pairs' to compare every pair.")
    return warnings, notes


def _labeled_reference(rows: list[list[Any]], options: dict[str, Any], result: api.Result) -> str:
    if not result.labeled:
        settings = result.analyses[0].settings if result.analyses else None
        if settings is not None and result.preset == "wb" and settings.preset_has_reference:
            return settings.preset_reference_protein
        if settings is not None and result.preset == "qpcr":
            return settings.preset_reference_gene
        return ""
    from .application import analysis as engine

    labels, _frame = engine.split_labels(rows)
    if labels is None:
        return ""
    try:
        return engine.labeled_reference(labels, result.analyses[0].settings)
    except Exception:  # noqa: BLE001 - only used for wording
        return ""


def _settings_used(settings: PrismConfig) -> dict[str, Any]:
    names = (*STATISTICS_OPTIONS, *PRESET_OPTIONS, *LOOK_OPTIONS)
    return {name: _clean(getattr(settings, name)) for name in names if hasattr(settings, name)}


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

_PRESETS = {
    "none": {
        "name": "Any groups",
        "table": "Header row of group names; each column is a group, each row a replicate. "
                 "Groups may have different n (leave cells empty). Two factors (e.g. time and "
                 "treatment): put the level of the first factor in a first column, repeated on "
                 "every replicate row, and set grouped_chart true. That gives one grouped chart "
                 "and a two-way ANOVA with interaction; the groups are compared within each "
                 "label. Every label/group cell needs at least 2 values. The labels may be "
                 "numbers (days, doses).",
        "example": [["Control", "Drug A", "Drug B"], [1.02, 1.85, 2.4], [0.97, 2.1, 2.2],
                    [1.1, 1.93, 2.6]],
        "grouped_example": [["Time", "Control", "Drug"], ["Day 1", 1.02, 1.31], ["Day 1", 0.97, 1.4],
                            ["Day 1", 1.1, 1.36], ["Day 3", 1.05, 2.2], ["Day 3", 0.99, 2.05],
                            ["Day 3", 1.08, 2.31]],
    },
    "wb": {
        "name": "Western blot (fold change)",
        "table": "Band intensities (background-subtracted, not normalized). Labeled layout: first "
                 "column holds the protein name of each row, then one column per group; a block "
                 "of rows per protein with the reference protein (loading control) last, and "
                 "replicate k of every protein on the k-th row of its block. Each target is "
                 "divided by the reference in the matching row, then by the control mean. "
                 "When each row is one independent experiment (a membrane, or one pass of "
                 "the lanes on it; the reference may be on another membrane), set "
                 "preset_wb_matched true: every row is divided by its own control instead "
                 "(preset_wb_normalize each_row, or control_mean) and the tests run on log "
                 "ratios matched by row (ratio paired t-test, repeated-measures ANOVA on "
                 "logs). paired is not needed for that. "
                 "Without a name column the table is plain intensities per group.",
        "example": [["Label", "Control", "siRNA"], ["p-AKT", 15230.5, 8120.25],
                    ["p-AKT", 14810.0, 7905.5], ["p-AKT", 15502.25, 8344.0],
                    ["GAPDH", 20110.0, 19876.5], ["GAPDH", 19850.75, 20012.0],
                    ["GAPDH", 20290.5, 20150.25]],
    },
    "qpcr": {
        "name": "qPCR (2^-ΔΔCt)",
        "table": "Labeled layout as for WB: first column holds the gene name of each row, the "
                 "reference gene last; raw Ct values (preset_input_format 'raw_ct', the labeled "
                 "default) or ΔCt values ('delta_ct'). Tests run on log2 fold change.",
        "example": [["Label", "Control", "Treated"], ["IL6", 27.81, 25.02], ["IL6", 27.95, 24.88],
                    ["IL6", 27.66, 25.31], ["GAPDH", 17.12, 17.2], ["GAPDH", 17.3, 17.05],
                    ["GAPDH", 17.01, 17.18]],
    },
    "cck8": {
        "name": "CCK-8 / MTT viability",
        "table": "OD values; columns are Blank (optional), Control and the doses or treatments. "
                 "Gives % viability (or inhibition) vs control; with numeric dose headers an IC50 "
                 "curve can be drawn (preset_dose_figure, preset_fit_ic50). "
                 "Single-plate technical wells can fit an IC50 point estimate; Blank is subtracted "
                 "automatically. Group significance tests require confirmed independent biological "
                 "replicates.",
        "example": [["Blank", "Control", "1", "10", "100"], [0.081, 1.452, 1.301, 0.902, 0.411],
                    [0.079, 1.498, 1.276, 0.951, 0.388], [0.083, 1.42, 1.334, 0.877, 0.402]],
    },
    "ldh": {
        "name": "LDH cytotoxicity",
        "table": "LDH absorbance; columns are spontaneous release (untreated cells, the "
                 "preset_control_group), maximum release (lysed cells, preset_max_group), an "
                 "optional medium blank and the treatments. Cytotoxicity (%) = (sample - "
                 "spontaneous) / (maximum - spontaneous) x 100 with the column means; the "
                 "maximum and blank columns are not plotted.",
        "example": [["Spontaneous", "Drug 1 uM", "Drug 10 uM", "Maximum"],
                    [0.212, 0.455, 0.802, 1.231], [0.225, 0.498, 0.851, 1.254],
                    [0.208, 0.472, 0.829, 1.219]],
    },
    "luciferase": {
        "name": "Dual luciferase reporter",
        "table": "One column per group: firefly readings in the top half, the Renilla readings "
                 "of the same wells in the same order in the bottom half. Each well's firefly / "
                 "Renilla ratio is divided by the control's mean ratio (control = 1).",
        "example": [["Vector", "WT 3'UTR", "Mut 3'UTR"], [15230, 7810, 14120],
                    [14870, 8125, 13980], [15510, 7590, 14630], [5120, 5210, 4980],
                    [4985, 5330, 5040], [5210, 5105, 5115]],
    },
    "migration": {
        "name": "Migration / invasion / colony formation",
        "table": "preset_count_readout 'count': cells per field or colonies per well, one column "
                 "per group, used as they are; 'relative': as a percent of the control's mean; "
                 "'closure' (wound healing): each column has the wound areas at 0 h in the top "
                 "half and the same wounds at the later time below, closure (%) = (A0 - At) / A0 "
                 "x 100.",
        "example": [["Control", "siRNA-1", "siRNA-2"], [182, 96, 104], [175, 88, 115],
                    [193, 101, 98]],
    },
    "superplot": {
        "name": "IF / IHC SuperPlot",
        "table": "Wide (official): row 1 group names, row 2 biological replicate IDs, "
                 "later rows technical measurements. Long: Group, Bio, optional Tech, Value "
                 "(or 组, 生物学重复, 技术重复, 数值). Technical measurements are averaged "
                 "per biological replicate; n is biological replicates. Each group needs at "
                 "least 3 biological replicates. Long tables are read "
                 "as they are and are not rewritten. preset_superplot_test 'means' (default) "
                 "or 'nested'. Missing or very unequal technical n adds a warning to choose "
                 "Nested; the test is not switched automatically.",
        "example": [["Control", "Control", "Control", "Drug", "Drug", "Drug"],
                    ["C1", "C2", "C3", "D1", "D2", "D3"],
                    [12.1, 13.0, 11.4, 8.4, 8.8, 7.9],
                    [11.8, 12.7, 11.6, 8.1, 8.5, 8.2]],
    },
    "elisa": {
        "name": "ELISA (standard curve)",
        "table": "Sample OD values per group, plus `standards`: concentrations as the header row "
                 "and OD replicates below. Concentrations are read off the fitted curve "
                 "(preset_elisa_fit_method: auto, four_pl, three_pl, linear, log_linear_reg, "
                 "interpolation).",
        "example": [["Control", "LPS"], [0.412, 1.105], [0.398, 1.188], [0.431, 1.062]],
        "standards_example": [[0, 15.6, 31.25, 62.5, 125, 250, 500, 1000],
                              [0.052, 0.118, 0.201, 0.355, 0.64, 1.05, 1.62, 2.11]],
    },
    "survival": {
        "name": "Survival (Kaplan–Meier)",
        "table": "Official MCP format: a long table with Time, Event and Group columns "
                 "(days is accepted as Time). A Prism survival wide table is also read: "
                 "elapsed time in the first column, one column per group, 1 or 0 in the "
                 "subject's group and empty elsewhere. Default coding is 1 = event, "
                 "0 = censored; other integer codes must be set with survival_event_code "
                 "and survival_censor_code. Time 0 is refused. At least 2 groups, at least "
                 "3 subjects per group, and at least 1 event. Default comparison is the "
                 "log-rank test; set survival_test to gehan_breslow_wilcoxon only when that "
                 "test was planned. Three or more groups get an overall test; pairwise "
                 "comparisons run only after a significant overall result, Holm by default "
                 "(survival_pairwise bonferroni is optional). Two groups also report the "
                 "log-rank and Mantel–Haenszel hazard ratios. Multivariable Cox regression, "
                 "stratified log-rank, time-dependent covariates, competing risks and mean "
                 "survival are not supported.",
        "example": [["Time", "Event", "Group"], [6, 1, "Drug"], [7, 0, "Drug"],
                    [10, 1, "Drug"], [4, 1, "Control"], [5, 1, "Control"], [9, 0, "Control"]],
        "prism_example": [["Time", "Drug", "Control"], [6, 1, None], [7, 0, None],
                          [10, 1, None], [4, None, 1], [5, None, 1], [9, None, 0]],
    },
}

# Boundaries for this branch. Kaplan–Meier survival and SuperPlot are supported.
# Multivariable Cox stays unsupported.
_SUPPORTED = [
    "Wide-table group comparisons, paired or unpaired",
    "Grouped charts and two-way ANOVA",
    "Western blot fold change",
    "qPCR (2^-ΔΔCt)",
    "CCK-8 / MTT viability and IC50",
    "ELISA standard curve",
    "LDH cytotoxicity",
    "Dual luciferase reporter",
    "Migration, invasion and colony formation",
    "IF / IHC SuperPlot",
    "Kaplan–Meier survival, log-rank, and Gehan–Breslow–Wilcoxon",
]
_UNSUPPORTED = [
    "2×2 or larger contingency tables, including Fisher exact and chi-square tests",
    "Multivariable Cox regression",
    "Correlation and regression",
    "Three-factor designs",
    "Repeated-measures two-way ANOVA",
]


def _choices(enum_type: type[Enum]) -> list[str]:
    return [item.value for item in enum_type]


_OPTION_HELP: dict[str, Any] = {
    "paired": "true only when the same subject, batch or experiment day appears in every group "
              "being compared (each row is one matched set). If the design is unclear, ask. For a "
              "Western blot whose rows are independent experiments, set preset_wb_matched true "
              "instead of paired.",
    "stats_method": _choices(StatsMethod),
    "data_type": _choices(DataType),
    "posthoc": "Correction used only after an omnibus test with 3 or more groups. Allowed values: "
               + ", ".join(_choices(PostHoc)) + ". auto follows the method and the comparison set: "
               "Dunnett when variances are treated as equal and only control comparisons are made; "
               "Tukey when variances are treated as equal and every pair is compared; Dunnett T3 "
               "when Welch is used and only control comparisons are made; Games-Howell when Welch "
               "is used and every pair is compared; Dunn after a rank test; Holm after paired "
               "repeated-measures tests (Bonferroni optional). The correction family is the set of "
               "comparisons actually made. Control-only comparisons are corrected for those k-1 "
               "comparisons, not for every pair.",
    "comparisons": "Which pairs are tested. Allowed values: " + ", ".join(_choices(ComparisonMode))
                   + ". auto compares every group with the control when a control is recognised, "
                   "otherwise every pair. vs_control compares each group with the control only. "
                   "all_pairs compares every pair. There is no uncorrected option for 3 or more "
                   "groups.",
    "control_group": "group every other group is compared with (comparisons 'vs_control')",
    "alpha": "significance level, default 0.05",
    "grouped_chart": "true: a table with a label column is one grouped chart (a cluster per "
                     "label, a series per data column) analysed as two factors; a first "
                     "column of numbers then counts as the labels",
    "grouped_stats": _choices(GroupedStats),
    "swap_factors": "grouped chart: the data columns become the clusters and the labels the series",
    "preset_control_group": "the control group of a preset; guessed from names when empty",
    "preset_has_reference": "WB: divide targets by a reference protein",
    "preset_reference_protein": "WB labeled: which protein is the reference (default: last)",
    "preset_wb_matched": "WB: true when each row is one independent experiment, false when the replicates are independent samples",
    "preset_wb_normalize": _choices(WBNormalize),
    "preset_reference_gene": "qPCR labeled: which gene is the reference (default: last)",
    "preset_input_format": ["raw_ct", "delta_ct"],
    "preset_blank_group": "CCK-8 and LDH: blank column; guessed from Blank-like names when empty",
    "preset_max_group": "LDH: maximum release column; guessed from Max/Lysis-like names when empty",
    "preset_count_readout": _choices(CountReadout),
    "preset_aggregate_by_sample": "migration: true averages fields that share a sample ID, then tests; default false keeps one n per row",
    "preset_tech_aggregate": ["mean", "median"],
    "preset_superplot_test": ["means", "nested"],
    "preset_superplot_bars": "true (default): draw group mean bars behind the SuperPlot points; false: points and error bars only",
    "preset_group_column": "SuperPlot long table: group column name; empty uses Group / 组",
    "preset_bio_column": "SuperPlot long table: biological replicate column; empty uses Bio / 生物学重复",
    "preset_tech_column": "SuperPlot long table: optional technical replicate column",
    "preset_value_column": "SuperPlot long table: value column; empty uses Value / 数值",
    "preset_readout": _choices(ViabilityReadout),
    "preset_dose_figure": _choices(DoseFigure),
    "preset_fit_ic50": "CCK-8: report IC50 (in `dose_response`; needs doses as column headers)",
    "preset_elisa_fit_method": ["auto", "four_pl", "three_pl", "linear", "log_linear_reg",
                                "interpolation"],
    "survival_test": ["logrank", "gehan_breslow_wilcoxon"],
    "survival_event_code": "integer code for an event; default 1",
    "survival_censor_code": "integer code for censoring; default 0",
    "survival_time_unit": "optional time unit written on the figure and in provenance",
    "survival_pairwise": ["holm", "bonferroni"],
    "survival_ci_band": "true: draw the pointwise 95% CI band (off by default)",
    "survival_median_line": "true: draw the median survival line when the median is defined (off by default)",
    "chart_type": _choices(ChartType),
    "error_bar": _choices(ErrorBarType),
    "title": "text", "x_label": "text", "y_label": "text",
    "figure_style": _choices(FigureStyle),
    "figure_size": _choices(FigureSize),
    "frame": "true: a box around the plot",
    "journal_palette": _choices(JournalPalette),
    "show_ns": "draw brackets for non-significant comparisons",
    "bracket_feet": "short ends on significance brackets",
    "annotation_format": _choices(AnnotationFormat),
    "hidden_comparisons": "[[group_a, group_b], ...] brackets not drawn (statistics unchanged)",
    "show_points": "draw the individual values",
    "cluster_letters": "grouped chart with two-way ANOVA: uppercase letters above the clusters "
                       "that compare the clusters (Tukey on marginal means)",
}


@server.tool(annotations=READ_ONLY)
@_tool
def list_presets() -> dict[str, Any]:
    """Show the XSTARS version, each preset's table layout with an example, the supported and
    unsupported analysis boundaries, and every setting.

    Call this first. `supported` lists analyses XSTARS must compute. `unsupported` lists analyses
    XSTARS does not support. `settings` lists allowed values (a list) or what a value means (text).
    Statistics settings change the numbers; look settings only change the figure and can be
    changed later with `redraw`.
    """
    def group(names: tuple[str, ...]) -> dict[str, Any]:
        return {name: _OPTION_HELP[name] for name in names}

    return {
        "xstars_version": api.version(),
        "analysis_version": api.ANALYSIS_VERSION,
        "supported": list(_SUPPORTED),
        "unsupported": list(_UNSUPPORTED),
        "presets": _PRESETS,
        "settings": {
            "statistics": group(STATISTICS_OPTIONS),
            "preset": group(PRESET_OPTIONS),
            "look": group(LOOK_OPTIONS),
        },
        "defaults": "XSTARS's built-in defaults (Auto test choice, mean ± SEM, bar + points); "
                    "never the user's saved Excel settings, so every computer gives the same result.",
    }


def _report(result: api.Result, rows: list[list[Any]], options: dict[str, Any],
            source: dict[str, str], *, figure: bool, save_base: Path | None = None,
            overwrite: bool = False, dpi: int = 300,
            extra: dict[str, Any] | None = None,
            more_notes: list[str] | None = None) -> CallToolResult:
    """What an analysis tells the agent; stores it for `redraw` and closes its figures."""
    draw = bool(figure or save_base)
    try:
        findings = [] if result.preset == "survival" else api.data_check(rows)
    except ValueError:
        findings = []
    reference = _labeled_reference(rows, options, result)
    warnings, notes = _warnings(result, options, findings, reference)
    notes += more_notes or []

    analyses = []
    for analysis in result.analyses:
        payload = _stats_payload(analysis)
        payload["methods_text"] = methods_paragraph(analysis, reference=reference,
                                                    standard_curve=result.standard_curve,
                                                    dose_response=result.dose_response)
        payload["figure_legend"] = significance_legend(analysis.settings)
        analyses.append(payload)

    figures: list[dict[str, Any]] = []
    images: list[ImageContent] = []
    if draw:
        drawn = [(a.name, "figure", a.figure) for a in result.analyses if a.figure is not None]
        drawn += [("", key.removesuffix("_figure"), fig) for key, fig in result.extra_figures.items()]
        for name, kind, fig in drawn:
            entry: dict[str, Any] = {"target": name, "kind": kind}
            if save_base is not None:
                suffix = "_".join(part for part in (name, "" if kind == "figure" else kind) if part)
                entry["path"] = _save(fig, _figure_target(save_base, suffix), overwrite, dpi)
            if figure:
                images.append(_preview(fig))
            figures.append(entry)

    record = {"result": result, "rows": rows, "reference": reference, "options": options}
    analysis_id = _remember(record)
    for analysis in result.analyses:
        if analysis.figure is not None:
            _close(analysis.figure)
    for fig in result.extra_figures.values():
        _close(fig)

    payload: dict[str, Any] = {
        "analysis_id": analysis_id,
        "xstars_version": api.version(),
        "analysis_version": api.ANALYSIS_VERSION,
        "preset": result.preset,
        "labeled": result.labeled,
        "fingerprint": result.fingerprint,
        "fingerprint_rule": api.FINGERPRINT_RULE,
        "source": source or None,
        "warnings": warnings,
        "notes": notes,
        "analyses": analyses,
        "figures": figures,
        "data_check": [_finding(item) for item in findings],
        "settings_used": _settings_used(result.analyses[0].settings) if result.analyses else {},
    }
    if result.standard_curve is not None:
        fit = result.standard_curve
        payload["standard_curve"] = {"method": fit.method, "equation": fit.equation_str,
                                     "r_squared": fit.r_squared, "params": fit.params,
                                     "concentration_range": list(fit.conc_range)}
    if result.dose_response is not None:
        payload["dose_response"] = result.dose_response
    payload.update(extra or {})
    return _result(payload, images)


@server.tool(annotations=WRITES_FILES)
@_tool
def analyze(
    preset: Preset = "none",
    table: Table | None = None,
    file: str | None = None,
    sheet: str | None = None,
    cell_range: str | None = None,
    standards: Table | None = None,
    standards_range: str | None = None,
    settings: dict[str, Any] | None = None,
    figure: bool = True,
    figure_path: str | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> CallToolResult:
    """Run the XSTARS analysis of one experiment: preset processing, test choice, all comparisons.

    Give the table either as `table` (rows with the header row first, or tab/comma-separated
    text) or as `file` (.xlsx/.xlsm/.csv/.tsv) with optional `sheet` and `cell_range` (A1, e.g.
    "B2:E9"; default: the sheet's used area). ELISA also needs `standards` (rows) or, from the
    same file, `standards_range`. `settings` takes the names listed by `list_presets`.

    Returns the test and why it was chosen, every comparison with its P value, n/mean/SD/SEM per
    group, the processed data, a Methods paragraph, a legend line, warnings, `fingerprint` and an
    `analysis_id` for `redraw`. When the answer reports these P values, cite that `analysis_id`
    and `fingerprint`. `analysis_id` is kept only while this server process runs; `fingerprint`
    plus the original table is the check across processes. CCK-8 with an IC50 or a dose curve
    adds `dose_response` (IC50, 95 % CI, fit).
    With `figure` the figure is shown to you; with `figure_path` it is also saved (PNG, SVG, PDF,
    TIFF or JPEG) with the data fingerprint and source recorded in the file. A labeled table
    gives one analysis and one figure per target (file name gets _<target>).
    """
    options = dict(settings or {})
    for name in SOURCE_OPTIONS:
        options.pop(name, None)
    rows, source = _load_table(table, file, sheet, cell_range)
    standard_rows = None
    if preset == "elisa":
        if standards_range:
            if not file:
                raise ToolError("standards_range reads from `file`; give the file, or pass "
                                "`standards` as rows.")
            standard_rows, _ = _read_file_table(file, sheet, standards_range)
        elif standards is not None:
            standard_rows, _ = _load_table(standards, None, None, None, "standards table")
        else:
            raise ToolError("ELISA needs the standards: `standards` rows (concentrations as "
                            "header, OD below) or `standards_range` in the same file.")
    save_base = _check_figure_path(figure_path) if figure_path else None
    draw = bool(figure or save_base)

    result = api.analyze(rows, preset, plot=draw, standards=standard_rows,
                         **options, **source)
    return _report(result, rows, options, source, figure=figure, save_base=save_base,
                   overwrite=overwrite, dpi=dpi)


@server.tool(annotations=WRITES_FILES)
@_tool
def redraw(
    analysis_id: str,
    look: dict[str, Any],
    figure_path: str | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> CallToolResult:
    """Redraw the figures of a stored analysis with a new look; the statistics are not rerun.

    `look` takes only look settings (chart_type, error_bar, title, x_label, y_label,
    figure_style, figure_size, frame, journal_palette, show_ns, bracket_feet, annotation_format,
    hidden_comparisons, show_points, cluster_letters). Changes add up over calls. A different
    test, control or table needs a new `analyze`, and so do letters when the analysis was run
    with stars or p-values. With `figure_path` the figures are saved as in `analyze`.
    """
    from .plot_engine import PlotEngine

    record = _recall(analysis_id)
    unknown = sorted(set(look) - set(LOOK_OPTIONS))
    if unknown:
        raise ToolError(
            f"redraw only changes the look; {', '.join(unknown)} would change the statistics or "
            "is not a setting. Run analyze with the new settings instead."
        )
    save_base = _check_figure_path(figure_path) if figure_path else None
    result: api.Result = record["result"]
    images: list[ImageContent] = []
    figures: list[dict[str, Any]] = []
    updated = []
    for analysis in result.analyses:
        settings = api.make_settings(analysis.settings, **look)
        if settings.annotation_format is AnnotationFormat.LETTERS and not _has_letters(analysis.stats):
            raise ToolError(
                "Letters come from comparing every pair, which this analysis did not store. "
                "Run analyze with annotation_format 'letters' instead."
            )
        if result.preset == "survival":
            from .survival import plot_survival

            from .survival import survival_provenance
            from .provenance import attach

            fig = plot_survival(
                analysis.stats, settings,
                ci_band=bool(settings.survival_ci_band),
                median_line=bool(settings.survival_median_line),
            )
            attach(fig, survival_provenance(settings, analysis.stats))
        else:
            fig = PlotEngine(settings).plot(analysis.data, analysis.stats)
        entry: dict[str, Any] = {"target": analysis.name, "kind": "figure"}
        if save_base is not None:
            entry["path"] = _save(fig, _figure_target(save_base, analysis.name), overwrite, dpi)
        images.append(_preview(fig))
        _close(fig)
        figures.append(entry)
        updated.append(replace(analysis, settings=settings, figure=None))
    result.analyses = updated
    notes = []
    if result.extra_figures:
        notes.append("Only the main figures were redrawn; the dose-response or standard-curve "
                     "figure keeps its look. Run analyze again to change it.")
    payload = {
        "analysis_id": analysis_id,
        "figures": figures,
        "notes": notes,
        "figure_legend": significance_legend(updated[0].settings) if updated else "",
        "look": {name: _clean(getattr(updated[0].settings, name)) for name in LOOK_OPTIONS}
        if updated else {},
    }
    return _result(payload, images)


def _finding(item: Any) -> dict[str, Any]:
    if is_dataclass(item):
        return _clean(asdict(item))
    keys = ("kind", "level", "groups", "text", "rows")
    return _clean({key: getattr(item, key, None) for key in keys})


@server.tool(annotations=READ_ONLY)
@_tool
def data_check(
    table: Table | None = None,
    file: str | None = None,
    sheet: str | None = None,
    cell_range: str | None = None,
) -> dict[str, Any]:
    """Look for groups or values that may have been entered twice (copy-paste slips).

    Takes the table as `analyze` does. Changes nothing and runs no statistics. Each finding
    has `kind`, `level` (warning/info), `groups`, `text` and `rows`; none means nothing stood out.
    """
    rows, source = _load_table(table, file, sheet, cell_range)
    findings = [_finding(item) for item in api.data_check(rows)]
    return {"findings": findings, "count": len(findings), "source": source or None}


@server.tool(annotations=READ_ONLY)
@_tool
def read_figure(path: str) -> dict[str, Any]:
    """Read the data fingerprint and provenance record an XSTARS figure file carries.

    Works on PNG, SVG, PDF, TIFF and JPEG saved by XSTARS. Says which workbook, sheet and range
    the data came from when the figure recorded it, and with which settings it was made.
    """
    info = api.read_figure(str(_path(path, "figure")))
    data = info.to_dict()
    data.update(source_workbook=info.source_workbook, source_sheet=info.source_sheet,
                source_range=info.source_range)
    return _clean(data)


@server.tool(annotations=READ_ONLY)
@_tool
def verify_figure(
    figure: str,
    workbook: str,
    sheet: str | None = None,
    cell_range: str | None = None,
) -> dict[str, Any]:
    """Check whether a workbook (.xlsx/.xlsm/.csv/.tsv) still holds the table a figure was drawn from.

    `status` is match (same cells; `matches` says where), changed (the recorded range now holds
    other values), no_match, no_fingerprint or unsupported_rule. A match helps find and re-check
    the data; it is not proof against tampering.
    """
    result = api.verify_figure(str(_path(figure, "figure")), str(_path(workbook, "workbook")),
                               sheet=sheet, cell_range=cell_range)
    data = result.to_dict()
    data["description"] = result.describe()
    return _clean(data)


@server.tool(annotations=READ_ONLY)
@_tool
def find_source(figure: str, folder: str, recursive: bool = True) -> dict[str, Any]:
    """Search a folder for the workbooks that hold a figure's data (matches first)."""
    results = api.find_source(str(_path(figure, "figure")), str(_path(folder, "folder")),
                              recursive=recursive)
    return {"results": [_clean({**item.to_dict(), "description": item.describe()})
                        for item in results],
            "count": len(results)}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_mode: Mode = "file"


def configure(mode: Mode) -> None:
    """Offer the tools and instructions of *mode*. The module starts in "file"."""
    global _mode

    def tools(of: Mode) -> dict[str, tuple[Any, ToolAnnotations]]:
        chosen: dict[str, tuple[Any, ToolAnnotations]] = {}
        if of != "excel":
            chosen.update(analyze=(analyze, WRITES_FILES), data_check=(data_check, READ_ONLY))
        if of != "file":
            from . import mcp_excel

            chosen.update({tool.__name__: (tool, READ_ONLY) for tool in mcp_excel.READING_TOOLS})
            chosen.update({tool.__name__: (tool, WRITES_WORKBOOK)
                           for tool in mcp_excel.WRITING_TOOLS})
        return chosen

    before, after = tools(_mode), tools(mode)
    for name in before.keys() - after.keys():
        server.remove_tool(name)
    for name, (tool, hints) in after.items():
        if name not in before:
            server.add_tool(tool, annotations=hints)
    server._lowlevel_server.instructions = _instructions(mode)
    _mode = mode


USAGE = """\
Usage: xstars mcp [--mode both|file|excel] [--check]
       xstars mcp install [--client claude|cursor] [--mode ...] [--print]

Serves XSTARS to an MCP client over stdio.
  --mode both    tables from files and pasted rows, and the workbook open in Excel (default)
  --mode file    files and pasted rows only; Excel is never contacted
  --mode excel   the workbook open in Excel only (Windows and Mac)
  --check        list the tools and exit
  install        add XSTARS to the client's settings file (a backup is kept)
"""


def _arguments(arguments: list[str]) -> Any:
    import argparse

    parser = argparse.ArgumentParser(prog="xstars mcp", usage=USAGE, add_help=False)
    parser.add_argument("--mode", choices=("both", "file", "excel"), default="both")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("-h", "--help", action="store_true")
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    """``xstars mcp``: serve over stdio. ``--check`` lists the tools and exits."""
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    if arguments[:1] == ["install"]:
        from .mcp_install import main as install

        return install(arguments[1:])
    options = _arguments(arguments)
    if options.help:
        print(USAGE, file=sys.stderr)
        return 0
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg")
    mode = options.mode
    if mode != "file":
        from .mcp_excel import unavailable_reason

        reason = unavailable_reason()
        if reason and mode == "excel":
            print(f"XSTARS MCP server: {reason}.", file=sys.stderr)
            return 2
        if reason:
            print(f"XSTARS MCP server: files and pasted tables only; {reason}.", file=sys.stderr)
            mode = "file"
    configure(mode)
    if options.check:
        import asyncio

        tools = asyncio.run(server.list_tools())
        print(f"XSTARS {api.version()} MCP server: {len(tools)} tools", file=sys.stderr)
        for tool in tools:
            print(f"  {tool.name}", file=sys.stderr)
        return 0
    server.run("stdio")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
