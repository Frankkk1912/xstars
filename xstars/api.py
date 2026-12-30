"""The public XSTARS API (stable within 1.x from 1.7.0).

Other programs, XLUMEN first, call XSTARS through this module only::

    from xstars import api

    result = api.analyze(table, preset="wb", plot=False)
    result.stats_table          # pairwise tests, as written to Excel
    result.fingerprint          # the table's data fingerprint
    api.save_figure(api.analyze(table).figure, "fig.pdf")
    api.verify_figure("fig.pdf", "data.xlsx")   # where the figure's data is

What stays the same within 1.x is listed in ``docs/contract/public-api.md``.
Anything not named there (other modules, private names) may change in any
release. Numbers change only when ``ANALYSIS_VERSION`` changes, and the
release notes say so.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from typing import Any

import pandas as pd

from . import __version__
from .config import ANALYSIS_VERSION, ExperimentPreset, PrismConfig
from .fingerprint import RULE as FINGERPRINT_RULE
from .fingerprint import data_fingerprint, table_rows
from .stats_engine import StatsResult
from .verify import FigureInfo, VerifyError, VerifyResult, find_source, read_figure, verify_figure

API_VERSION = "1.0"
PRESETS = tuple(preset.value for preset in ExperimentPreset)

__all__ = [
    "ANALYSIS_VERSION",
    "API_VERSION",
    "FINGERPRINT_RULE",
    "PRESETS",
    "Analysis",
    "FigureInfo",
    "Result",
    "VerifyError",
    "VerifyResult",
    "analyze",
    "analyze_survival",
    "find_source",
    "fingerprint",
    "loading_table",
    "make_settings",
    "read_protocol",
    "read_figure",
    "save_figure",
    "verify_figure",
    "version",
]


def version() -> str:
    """The installed XSTARS version, e.g. ``"1.7.0"``."""
    return __version__


@dataclass
class Analysis:
    """One analyzed data set: the whole table, or one target of a labeled table."""

    name: str  # the target protein or gene; "" for an unlabeled table
    data: pd.DataFrame  # after the preset's transform (fold change, % viability, ...)
    stats: StatsResult
    settings: PrismConfig  # every setting used, preset defaults filled in
    figure: Any = None  # matplotlib Figure, or None with plot=False

    @property
    def stats_table(self) -> pd.DataFrame:
        """Pairwise comparisons: Group A, Group B, Test, Statistic, p-value, Significance."""
        return self.stats.to_dataframe()

    @property
    def summary(self) -> list[list[str]]:
        """The label/value rows of the Statistics summary written to Excel."""
        return [list(row) for row in self.stats.summary]

    @property
    def provenance(self) -> dict[str, Any]:
        """What ``save_figure`` writes into the file (see figure-metadata.md)."""
        from .provenance import analysis_provenance

        return analysis_provenance(self.settings, self.stats)


@dataclass
class Result:
    """Everything one ``analyze`` call produced."""

    preset: str
    fingerprint: str  # "" only if the table had no cells to fingerprint
    analyses: list[Analysis]
    labeled: bool = False  # True: one Analysis per target (WB/qPCR with labels)
    # Extra figures, e.g. "dose_response_figure" (CCK-8 with both figures)
    # and "standard_curve_figure" (ELISA).
    extra_figures: dict[str, Any] = field(default_factory=dict)
    standard_curve: Any = None  # ELISA: the fitted CurveFitResult
    # CCK-8 with a curve or an IC50: "ic50", "ic50_text", "ic50_95ci", "unit" ...
    dose_response: dict[str, Any] | None = None

    def _single(self) -> Analysis:
        if len(self.analyses) != 1:
            names = ", ".join(a.name for a in self.analyses)
            raise ValueError(f"This result has one analysis per target ({names}); use .analyses.")
        return self.analyses[0]

    @property
    def data(self) -> pd.DataFrame:
        return self._single().data

    @property
    def stats(self) -> StatsResult:
        return self._single().stats

    @property
    def stats_table(self) -> pd.DataFrame:
        return self._single().stats_table

    @property
    def figure(self) -> Any:
        return self._single().figure

    @property
    def settings(self) -> PrismConfig:
        return self._single().settings

    def target(self, name: str) -> Analysis:
        for analysis in self.analyses:
            if analysis.name == name:
                return analysis
        raise KeyError(name)


def fingerprint(table: Any) -> str:
    """The data fingerprint (rule ``xstars-fp-1``) of a table.

    *table* is a DataFrame (column names are the header row), tab-separated
    text, or rows of cells with the header row first.
    """
    return data_fingerprint(table_rows(table))


def data_check(table: Any) -> list[Any]:
    """Groups or values in *table* that may have been entered twice.

    *table* is what ``analyze`` takes; a first column of names is left out.
    Returns the findings of ``xstars.integrity`` (each with ``kind``,
    ``level``, ``groups``, ``text``, ``rows``); an empty list when nothing
    stands out. Nothing is changed and no statistics are run.
    """
    from .application import analysis as engine
    from .integrity import check_frame

    rows = table_rows(table)
    if not rows or not rows[0]:
        raise ValueError("The table needs a header row and data rows.")
    headers = [str(value).strip() for value in rows[0]]
    if len(headers) != len(set(headers)):
        # SuperPlot wide tables repeat the group name. Read each column by
        # position so a duplicate header is not treated as one Series.
        width = len(headers)
        body = [list(row) + [None] * (width - len(row)) for row in rows[1:]]
        if not body:
            return []
        frame = pd.DataFrame(body)
        for index in range(width):
            frame.isetitem(index, pd.to_numeric(frame.iloc[:, index], errors="coerce"))
        frame.columns = headers
        frame = frame.dropna(how="all").reset_index(drop=True)
        return check_frame(frame)
    _labels, frame = engine.split_labels(rows)
    return check_frame(frame)


def make_settings(settings: PrismConfig | Mapping[str, Any] | None = None, **options: Any) -> PrismConfig:
    """Settings from a ``PrismConfig``, a dict of its field names, and keywords.

    Enum fields take the enum or its value (``stats_method="welch"``).
    Defaults are XSTARS's built-in ones, never the user's saved Excel
    settings, so a call gives the same result on every computer.
    """
    if isinstance(settings, PrismConfig):
        config = replace(settings)
        values: dict[str, Any] = dict(options)
    else:
        config = PrismConfig()
        values = {**dict(settings or {}), **options}
    known = {item.name: item for item in fields(PrismConfig)}
    changes: dict[str, Any] = {}
    for name, value in values.items():
        if name not in known:
            raise TypeError(f"Unknown XSTARS setting: {name!r}")
        current = getattr(config, name)
        if isinstance(current, Enum) and not isinstance(value, Enum):
            enum_type = type(current)
            try:
                value = enum_type(value)
            except ValueError:
                try:
                    value = enum_type[str(value).upper()]
                except KeyError:
                    allowed = ", ".join(repr(item.value) for item in enum_type)
                    raise ValueError(f"{name} must be one of {allowed}; got {value!r}") from None
        changes[name] = value
    return replace(config, **changes)


def _preset(value: Any) -> ExperimentPreset:
    if isinstance(value, ExperimentPreset):
        return value
    text = str(value or "none").strip().lower().replace("-", "").replace("_", "")
    aliases = {"": "none", "generic": "none", "westernblot": "wb"}
    text = aliases.get(text, text)
    try:
        return ExperimentPreset(text)
    except ValueError:
        raise ValueError(f"preset must be one of {', '.join(PRESETS)}; got {value!r}") from None


def _table_fingerprint(rows: list[list[Any]]) -> str:
    try:
        return data_fingerprint(rows)
    except ValueError:
        return ""


def _resolve_settings(
    rows: list[list[Any]],
    preset: str | ExperimentPreset,
    settings: PrismConfig | Mapping[str, Any] | None,
    options: Mapping[str, Any],
) -> tuple[PrismConfig, Any, Any]:
    """The settings an analysis of *rows* runs with, and the table split in labels and values.

    Fills in what the Excel dialog would: the control, blank and LDH maximum
    release guessed from the names, and the reference of a labeled WB or qPCR
    table.
    """
    from .application import analysis as engine

    config = make_settings(settings, **options)
    config = replace(config, experiment_preset=_preset(preset), export_path="")
    if not rows or not rows[0]:
        raise ValueError("The table needs a header row and data rows.")
    if not config.data_sha256:
        config = replace(config, data_sha256=_table_fingerprint(rows))

    # A grouped chart's cluster names, numbers included, are no group: read
    # them before the preset's control and reference are guessed.
    labels, frame = engine.grouped_labels(*engine.split_labels(rows), config)
    groups = [str(column) for column in frame.columns]
    explicit = set(options) | (
        set(settings) if isinstance(settings, Mapping) else set()
    )
    kind = config.experiment_preset
    engine.fill_preset_groups(config, groups)
    if (
        labels is not None
        and kind in (ExperimentPreset.WB, ExperimentPreset.QPCR)
        and "preset_has_reference" not in explicit
        and not isinstance(settings, PrismConfig)
    ):
        config = replace(config, preset_has_reference=True)
    return config, labels, frame


def analyze_survival(
    table: Any,
    *,
    settings: PrismConfig | Mapping[str, Any] | None = None,
    plot: bool = True,
    **options: Any,
) -> Result:
    """Kaplan–Meier survival analysis of a long table or a Prism survival table.

    *table* is a long table with Time, Event and Group columns (the MCP
    format), or a Prism survival wide table (elapsed time in the first
    column, one group column per treatment). Default coding is 1 = event,
    0 = censored. The default comparison is the log-rank test.

    Multivariable Cox regression is not supported. Excel / WPS ribbon entry
    and MCP ``list_presets`` are a follow-up; this function is the core.
    """
    from .survival import run_survival

    rows = table_rows(table)
    config = make_settings(settings, **options)
    data_sha256 = _table_fingerprint(rows)
    if data_sha256 and not config.data_sha256:
        config = replace(config, data_sha256=data_sha256)
    parsed, stats_result, figure, config = run_survival(rows, config, plot=plot)
    result = Result(preset="survival", fingerprint=data_sha256, analyses=[
        Analysis("", parsed.frame(), stats_result, config, figure),
    ])
    return result


def analyze(
    table: Any,
    preset: str | ExperimentPreset = "none",
    *,
    settings: PrismConfig | Mapping[str, Any] | None = None,
    plot: bool = True,
    standards: Any = None,
    **options: Any,
) -> Result:
    """Analyze a table the way the Excel add-in does, without Excel.

    *table* is what a user would select in Excel: a DataFrame (columns are
    groups) or rows of cells with the header row first. A first column of
    names (protein or gene) makes WB and qPCR tables "labeled": each target
    is analyzed against the reference, as in Excel.

    *preset* is ``"none"``, ``"wb"``, ``"qpcr"``, ``"cck8"``, ``"elisa"``,
    ``"ldh"``, ``"luciferase"`` or ``"migration"`` (the last three from 1.8),
    or ``"superplot"`` (nested IF/IHC tables: n is biological replicates).
    ``"survival"`` runs Kaplan–Meier analysis; see ``analyze_survival``.
    ELISA also needs *standards*: the standard table, concentrations as the
    header row and OD values below.

    *settings* and keyword *options* are ``PrismConfig`` fields (see
    ``make_settings``). As in the Excel dialog, an empty control group is
    guessed from the group names and a CCK-8 blank from "Blank"-like names
    (for LDH: the spontaneous release, blank and maximum release columns).

    With ``plot=False`` only the numbers are computed (faster; no figures).
    """
    from .application import analysis as engine

    if str(preset or "").strip().lower().replace("-", "").replace("_", "") == "survival":
        return analyze_survival(table, settings=settings, plot=plot, **options)
    rows = table_rows(table)
    kind = _preset(preset)
    config = make_settings(settings, **options)
    config = replace(config, experiment_preset=kind, export_path="")
    if not rows or not rows[0]:
        raise ValueError("The table needs a header row and data rows.")
    data_sha256 = _table_fingerprint(rows)
    if not config.data_sha256:
        config = replace(config, data_sha256=data_sha256)
    if kind is ExperimentPreset.SUPERPLOT or (
        kind is ExperimentPreset.MIGRATION and config.preset_aggregate_by_sample
    ):
        single = engine.analyze_superplot(rows, config, plot=plot)
        result = Result(preset=kind.value, fingerprint=data_sha256, analyses=[
            Analysis(
                "", single.transformed_data, single.stats_result, single.render_config,
                single.figure,
            )
        ])
        return result

    config, labels, frame = _resolve_settings(rows, preset, settings, options)
    kind = config.experiment_preset

    result = Result(preset=kind.value, fingerprint=data_sha256, analyses=[])
    if engine.uses_grouped_chart(labels, config):
        grouped = engine.analyze_grouped_frame(labels, frame, config, plot=plot)
        result.analyses = [Analysis(
            "", grouped.transformed_data, grouped.stats_result, grouped.render_config,
            grouped.figure,
        )]
        return result
    if engine.uses_labeled_rows(labels, config):
        labeled = engine._analyze_labeled(
            labels, frame, config, start_row=1, start_column=1, plot=plot
        )
        result.labeled = True
        result.analyses = [
            Analysis(t.name, t.transformed_data, t.stats_result, t.render_config, t.figure)
            for t in labeled.target_results
        ]
        return result

    standard_frame = None
    if kind is ExperimentPreset.ELISA:
        if standards is None:
            raise ValueError("ELISA needs standards: the standard table (concentration headers, OD rows).")
        from .config import keeps_zero_standards
        from .data_handler import DataHandler
        from .tools.standard_curve import fit_standard_curve, wide_to_conc_od

        standard_rows = table_rows(standards)
        standard_frame = DataHandler.from_values(standard_rows)
        conc, od = wide_to_conc_od(standard_frame)
        if len(conc) < 2:
            raise ValueError("A standard curve needs at least 2 valid points.")
        fit = config.elisa_fit_result or fit_standard_curve(
            conc, od, config.preset_elisa_fit_method,
            zero_standards=keeps_zero_standards(config.analysis_version),
        )
        config = replace(config, elisa_fit_result=fit)
        result.standard_curve = fit

    single = engine.analyze_dataframe(frame, config, plot=plot)
    result.analyses = [
        Analysis("", single.transformed_data, single.stats_result, single.render_config, single.figure)
    ]
    result.dose_response = engine.dose_response_fit(single.preset, single.render_config)
    if plot:
        result.extra_figures.update(single.extra_figures)
        if standard_frame is not None:
            curve_config = replace(config, data_sha256=fingerprint(standards))
            _fit, curve = engine.plot_standard_curve(
                standard_frame, curve_config, fit_result=result.standard_curve
            )
            result.extra_figures["standard_curve_figure"] = curve
    return result


def read_protocol(path_or_text: str) -> Any:
    """Read a protocol file (``.xstars-protocol.json``) from a path or its text.

    Returns a ``ProtocolFile`` with ``kind``, ``name``, ``settings``,
    ``author``, ``description``, ``license``, ``code()`` and ``skipped``
    (keys this XSTARS did not know and left out). A file that is not a valid
    protocol raises ``ValueError`` saying why. The format is in
    ``docs/contract/protocol-file.md``.
    """
    from . import protocol_file

    text = str(path_or_text)
    if text.lstrip().startswith("{"):
        return protocol_file.loads(text)
    return protocol_file.read(text)


def loading_table(
    standards: Any, samples: Any, protocol: Any = None, *, fit_method: str | None = None
) -> pd.DataFrame:
    """A protein loading table from a BCA (or Bradford) plate, from 1.8.

    *standards*: header row of standard concentrations (in the protocol's
    standard unit), OD rows below. *samples*: header row of sample names,
    one OD row per well. *protocol*: a ``ProtocolFile`` from
    :func:`read_protocol`, a settings mapping, or ``None`` for the built-in
    default (2 µg/µL in 100 µL, 5x loading buffer, PBS). *fit_method*
    overrides the protocol's curve fit.

    Returns the table as written to Excel: per sample the assay and stock
    concentration, the volumes to pipette and a note; ``attrs`` holds
    ``"protocol_code"``, ``"aim"`` and ``"notes"``.
    """
    from . import protocol_file
    from .config import keeps_zero_standards
    from .data_handler import DataHandler
    from .tools.protein_loading import LoadingProtocol
    from .tools.protein_loading import loading_table as _loading_table
    from .tools.standard_curve import fit_standard_curve, wide_to_conc_od

    if protocol is None:
        chosen = protocol_file.builtin()[0]
    elif isinstance(protocol, protocol_file.ProtocolFile):
        chosen = protocol
    elif isinstance(protocol, LoadingProtocol):
        chosen = protocol_file.ProtocolFile("bca-loading", "Custom", protocol)
    elif isinstance(protocol, Mapping):
        settings, unknown = LoadingProtocol.from_settings(dict(protocol))
        if unknown:
            raise ValueError(f"Unknown loading settings: {', '.join(sorted(unknown))}")
        chosen = protocol_file.ProtocolFile("bca-loading", "Custom", settings)
    else:
        raise TypeError("protocol must be a ProtocolFile, LoadingProtocol, mapping or None")
    if chosen.kind != "bca-loading":
        raise ValueError(f"Protocol kind {chosen.kind!r} is not a loading protocol.")
    settings = chosen.settings
    settings.check()

    conc, od = wide_to_conc_od(DataHandler.from_values(table_rows(standards)))
    if len(conc) < 2:
        raise ValueError("A standard curve needs at least 2 valid points.")
    fit = fit_standard_curve(
        conc, od, fit_method or settings.fit_method,
        zero_standards=keeps_zero_standards(ANALYSIS_VERSION),
    )
    sample_frame = DataHandler.from_values(table_rows(samples))
    table = _loading_table(fit, sample_frame, settings)
    rows = table.values()
    frame = pd.DataFrame(rows[1:], columns=rows[0])
    frame.attrs.update(
        protocol_code=chosen.code(), aim=settings.describe(), notes=list(table.notes),
        fit_method=fit.method,
    )
    return frame


def save_figure(figure: Any, path: str, dpi: int = 300) -> None:
    """Save a figure from ``analyze`` with XSTARS's export settings.

    The file gets the data fingerprint and provenance (PNG, SVG, PDF, TIFF,
    JPEG) and keeps text editable in PDF and SVG.
    """
    from .plot_engine import export_figure

    if figure is None:
        raise ValueError("No figure: analyze(..., plot=True) draws one.")
    export_figure(figure, str(path), dpi)
