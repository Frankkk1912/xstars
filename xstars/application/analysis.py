"""Host-independent XSTARS analysis use cases.

This module owns data transformation, statistics, plotting, artifact creation,
and writeback-plan construction.  Excel/WPS adapters remain responsible only
for reading a selection, presenting dialogs, and executing a WritebackPlan.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import ceil
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ..annotations import layout_notice
from ..config import (
    CountReadout,
    DoseFigure,
    ExperimentPreset,
    PrismConfig,
    ViabilityReadout,
    WBNormalize,
    keeps_zero_standards,
    matched_wb_rows,
)
from ..control import is_control_name
from ..data_handler import DataHandler
from ..look import look_for
from ..plot_engine import (
    PlotEngine,
    export_figure,
    fit_canvas,
    new_figure,
    resolve_figsize,
    style_for,
)
from ..presets import BasePreset, get_preset
from ..fingerprint import data_fingerprint
from ..provenance import attach, curve_provenance, source_location, workbook_file_name
from ..presets.cck8 import CCK8FitInfo, CCK8Options, CCK8Preset
from ..presets.elisa import ELISAOptions, ELISAPreset
from ..presets.ldh import LDHOptions, guess_max_group, guess_spontaneous_group
from ..presets.luciferase import LuciferaseOptions
from ..presets.migration import MigrationOptions
from ..superplot import (
    analyze_table as analyze_superplot_table,
    attach_plot_data,
    keep_shared_bio,
    parse_table as parse_superplot_table,
)
from ..presets.qpcr import QPCROptions, QPCRPreset
from ..presets.reference import is_reference_name, resolve_reference
from ..presets.wb import WBOptions
from ..stats_engine import StatsEngine, StatsResult
from ..two_way import analyze_grouped, grouped_frame, with_swap
from ..tools.reshape import LONG_TO_WIDE, ReshapeChoice
from ..tools.reshape import reshape as reshape_table
from ..tools.reshape import title as reshape_title
from ..tools.standard_curve import (
    BackCalculation,
    CurveFitResult,
    back_calculate_frame,
    fit_standard_curve,
    wide_to_conc_od,
)
from .contracts import (
    ContractError,
    ErrorCode,
    MAX_SELECTION_ROWS,
    ImageWriteback,
    SelectionPayload,
    TableWriteback,
    WritebackPlan,
    cell_to_a1,
    parse_cell,
)

DOSE_CURVE_SOURCE = "dose_response_figure"


def with_fingerprint(config: PrismConfig, rows: Any) -> PrismConfig:
    """*config* with the fingerprint of the selected table, unless it has one.

    A table that cannot be fingerprinted (empty) leaves the config as it is:
    the figure is still made, only without the fingerprint.
    """
    if config.data_sha256:
        return config
    try:
        return replace(config, data_sha256=data_fingerprint(rows))
    except (TypeError, ValueError):
        return config


def with_source(config: PrismConfig, payload: SelectionPayload) -> PrismConfig:
    """*config* with *payload*'s fingerprint, workbook file name, sheet and range.

    A source the caller already set is kept. The payload's workbook name
    counts only when it is a file name (``data.xlsx``): a workbook that was
    never saved is called "Book1" or "工作簿1", which names no file.
    """
    config = with_fingerprint(config, payload.values)
    if config.source_sheet or config.source_range:
        return config
    workbook = config.source_workbook or workbook_file_name(payload.workbook)
    where = source_location(workbook, payload.sheet, payload.address)
    return replace(config, **where)


@dataclass
class AnalysisResult:
    """Pure analysis outputs plus a host-neutral writeback description."""

    transformed_data: pd.DataFrame
    stats_result: StatsResult
    figure: Any
    # The settings the analysis used: a copy of the caller's with the
    # preset's defaults filled in (Y label, CCK-8 control, dose curve).
    render_config: PrismConfig
    preset: BasePreset | None = None
    writeback_plan: WritebackPlan = field(default_factory=WritebackPlan)
    extra_figures: dict[str, Any] = field(default_factory=dict)
    extra_render_data: dict[str, pd.DataFrame] = field(default_factory=dict)
    # Settings of extra figures that are drawn differently from the primary one.
    extra_render_configs: dict[str, PrismConfig] = field(default_factory=dict)

    @property
    def figure_sources(self) -> dict[str, Any]:
        """In-process figure registry used by host plan executors."""
        return {"primary_figure": self.figure, **self.extra_figures}

    @property
    def render_data_sources(self) -> dict[str, pd.DataFrame]:
        return {"primary_figure": self.transformed_data, **self.extra_render_data}


@dataclass
class TargetAnalysisResult:
    """One target from a labeled WB/qPCR selection."""

    name: str
    transformed_data: pd.DataFrame
    stats_result: StatsResult
    figure: Any
    render_config: PrismConfig


@dataclass
class LabeledAnalysisResult:
    """Per-target outputs for a labeled WB/qPCR selection."""

    target_results: list[TargetAnalysisResult]
    preset: BasePreset
    writeback_plan: WritebackPlan = field(default_factory=WritebackPlan)

    @property
    def figure_sources(self) -> dict[str, Any]:
        """In-process figure registry keyed by each writeback image."""
        return {
            f"target_figure_{index}": target.figure
            for index, target in enumerate(self.target_results, start=1)
        }


@dataclass
class TransformResult:
    """Transform-only output and its host-neutral writeback description."""

    transformed_data: pd.DataFrame
    writeback_plan: WritebackPlan
    target_data: list[tuple[str, pd.DataFrame]] = field(default_factory=list)


@dataclass
class StandardCurveResult:
    """Standard-curve fit, figure, and host-neutral writeback description."""

    standard_data: pd.DataFrame
    fit_result: CurveFitResult
    figure: Any
    writeback_plan: WritebackPlan

    @property
    def figure_sources(self) -> dict[str, Any]:
        return {"primary_figure": self.figure}


def guess_control(groups: list[str]) -> str:
    """Pick the most likely control group from column names.

    Presets always need a control: without a control-like name (Control,
    DMSO, siNC, 对照组, ...) the first group that is not a blank is used.
    """
    for group in groups:
        if is_control_name(group):
            return group
    if len(groups) >= 2 and groups[0].lower() in ("blank", "blk", "bg", "background"):
        return groups[1]
    return groups[0]


def uses_labeled_rows(labels: pd.Series | None, config: PrismConfig) -> bool:
    """Whether a selection gets the per-target WB/qPCR analysis.

    That needs row labels (protein or gene names) and "Has reference". Labels
    that name a reference with the box unticked would otherwise be dropped
    and the target and reference rows analysed as one group, so that stops.
    """
    if labels is None or config.experiment_preset not in (
        ExperimentPreset.WB, ExperimentPreset.QPCR,
    ):
        return False
    if config.preset_has_reference:
        return True
    names = list(dict.fromkeys(str(label) for label in labels))
    references = [name for name in names if is_reference_name(name)]
    if references and len(names) > 1:
        kind = "protein" if config.experiment_preset is ExperimentPreset.WB else "gene"
        raise ValueError(
            f"The rows are labeled {', '.join(names)}. Tick \"Has reference "
            f"{kind}\" to analyze each target against {references[-1]}."
        )
    return False


def uses_grouped_chart(labels: pd.Series | None, config: PrismConfig) -> bool:
    """Whether a selection is drawn as one grouped chart (from 1.8).

    That is the user's choice (``grouped_chart``) and needs a label column.
    """
    if not config.grouped_chart:
        return False
    if labels is None:
        raise ValueError(
            "A grouped chart needs a label column: put the name of each row's "
            "cluster (time point, genotype, gene, ...) in the first column. "
            "Numbers work as names when each one stands on at least two rows."
        )
    return True


def _label_text(value: Any) -> str:
    """A cell as a cluster name: 3.0 from a sheet reads "3"."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def first_column_as_labels(
    frame: pd.DataFrame,
) -> tuple[pd.Series | None, pd.DataFrame]:
    """Read a numeric first column as the cluster names of a grouped chart.

    A first column of numbers (days, doses, passages) is data to every other
    analysis, so it is read as names only when a grouped chart is asked for,
    and only when it can be one: two more columns to compare, a name on every
    row, and each name on at least two rows. Otherwise ``(None, frame)``.
    """
    if frame.shape[1] < 3:
        return None, frame
    values = frame.iloc[:, 1:]
    valid = ~values.isna().all(axis=1)
    first = pd.Series(frame.iloc[:, 0]).loc[valid]
    if first.empty or first.isna().any():
        return None, frame
    labels = first.map(_label_text).reset_index(drop=True)
    if labels.value_counts().min() < 2:
        return None, frame
    labels.name = frame.columns[0]
    return labels, values.loc[valid].reset_index(drop=True)


def grouped_labels(
    labels: pd.Series | None, frame: pd.DataFrame, config: PrismConfig
) -> tuple[pd.Series | None, pd.DataFrame]:
    """The label column a grouped chart uses, numbers included.

    A selection that already has names in its first column, or one that is
    not drawn as a grouped chart, comes back unchanged.
    """
    if labels is not None or not config.grouped_chart:
        return labels, frame
    return first_column_as_labels(frame)


def labeled_reference(labels: pd.Series, config: PrismConfig) -> str:
    """The reference protein or gene a labeled analysis divides by."""
    chosen = (
        config.preset_reference_protein
        if config.experiment_preset is ExperimentPreset.WB
        else config.preset_reference_gene
    )
    return resolve_reference(list(dict.fromkeys(str(label) for label in labels)), chosen)


def guess_blank(groups: list[str]) -> str:
    """Pick the most likely blank group, or an empty string."""
    for group in groups:
        if group.lower() in ("blank", "blk", "bg", "background"):
            return group
    return ""


def _blank_min_n_overrides(
    df: pd.DataFrame,
    config: PrismConfig | None,
    *,
    guess_when_unset: bool = False,
) -> dict[str, int] | None:
    """CCK-8 / LDH Blank columns may have one value; other columns still need 3."""
    columns = [str(column) for column in df.columns]
    blank = ""
    preset = None if config is None else config.experiment_preset
    if preset in (ExperimentPreset.CCK8, ExperimentPreset.LDH):
        blank = (config.preset_blank_group if config is not None else "") or ""
        if not blank and guess_when_unset:
            blank = guess_blank(columns)
    elif guess_when_unset and preset in (None, ExperimentPreset.NONE):
        # Selection is read before the dialog chooses a preset.
        blank = guess_blank(columns)
    if blank and blank in columns:
        return {blank: 1}
    return None


def validate_analysis_frame(
    df: pd.DataFrame,
    config: PrismConfig | None = None,
    *,
    guess_when_unset: bool = False,
) -> None:
    """Validate a wide table, allowing one value in a CCK-8 / LDH Blank column."""
    DataHandler.validate(
        df,
        min_n_by_column=_blank_min_n_overrides(
            df, config, guess_when_unset=guess_when_unset
        ),
    )


def validate_dialog_frame(df: pd.DataFrame) -> None:
    """Validate a selection before the settings dialog chooses the preset.

    The user may still pick CCK-8 or LDH and name any column as Blank, so one
    column may have 1 or 2 values. Every other column still needs 3. A column
    with no values is never a usable Blank.
    """
    n_groups = len(df.columns)
    if n_groups < 2:
        raise ValueError(f"Need at least 2 groups, got {n_groups}.")
    empty: list[tuple[str, int]] = []
    sparse: list[tuple[str, int]] = []
    for col in df.columns:
        n = int(df[col].dropna().shape[0])
        if n < 1:
            empty.append((str(col), n))
        elif n < 3:
            sparse.append((str(col), n))
    next_steps = (
        "Optional next steps: add independent replicates; if these "
        "rows are technical repeats, average them by biological "
        "replicate first; if this is a Blank or background column, "
        "check that the CCK-8 or LDH preset recognised it. "
        "XSTARS does not rewrite the table."
    )
    if empty:
        col, n = empty[0]
        raise ValueError(
            f"Group '{col}' has only {n} valid values (minimum 1). {next_steps}"
        )
    if len(sparse) > 1:
        named = ", ".join(f"'{col}'" for col, _ in sparse)
        raise ValueError(
            f"Groups {named} have fewer than 3 valid values. "
            "Only one Blank or background column may have fewer than 3; "
            f"every other group needs at least 3. {next_steps}"
        )


def guess_max(groups: list[str]) -> str:
    """Pick the most likely LDH maximum release column, or an empty string."""
    return guess_max_group(groups)


def guess_preset_control(kind: ExperimentPreset, groups: list[str]) -> str:
    """The control a preset starts from: for LDH the spontaneous release."""
    if kind is ExperimentPreset.LDH:
        spontaneous = guess_spontaneous_group(groups)
        if spontaneous:
            return spontaneous
    return guess_control(groups)


def fill_preset_groups(config: PrismConfig, groups: list[str]) -> None:
    """Fill the columns a preset needs and the user left empty, in place.

    The control (for LDH the spontaneous release), a CCK-8 or LDH blank
    and the LDH maximum release are guessed from the group names.
    """
    kind = config.experiment_preset
    if kind is ExperimentPreset.NONE or not groups:
        return
    if not config.preset_control_group:
        config.preset_control_group = guess_preset_control(kind, groups)
    if kind in (ExperimentPreset.CCK8, ExperimentPreset.LDH) and not config.preset_blank_group:
        config.preset_blank_group = guess_blank(groups)
    if kind is ExperimentPreset.LDH and not config.preset_max_group:
        config.preset_max_group = guess_max(groups)


def wb_each_row(config: PrismConfig) -> bool:
    """Whether WB fold changes divide each row by its own control.

    With one experiment per row, unless the user chose the mean of the controls.
    """
    return matched_wb_rows(config) and config.preset_wb_normalize is WBNormalize.EACH_ROW


def build_preset_options(
    config: PrismConfig,
) -> (
    WBOptions | QPCROptions | CCK8Options | ELISAOptions
    | LDHOptions | LuciferaseOptions | MigrationOptions | None
):
    """Map flat PrismConfig fields to the selected preset options DTO."""
    preset_type = config.experiment_preset
    if preset_type == ExperimentPreset.WB:
        return WBOptions(
            control_group=config.preset_control_group,
            has_reference=config.preset_has_reference,
            reference_protein=config.preset_reference_protein,
            each_row=wb_each_row(config),
        )
    if preset_type == ExperimentPreset.QPCR:
        return QPCROptions(
            control_group=config.preset_control_group,
            # Without row labels, "Has reference gene" is the raw Ct layout:
            # target rows on top, reference rows below (as for WB).
            input_format=(
                "raw_ct" if config.preset_has_reference else config.preset_input_format
            ),
            reference_gene=config.preset_reference_gene,
        )
    if preset_type == ExperimentPreset.CCK8:
        concentrations: list[float] = []
        if config.preset_concentrations:
            try:
                concentrations = [
                    float(value.strip())
                    for value in config.preset_concentrations.split(",")
                    if value.strip()
                ]
            except ValueError as exc:
                raise ValueError(
                    "Concentrations must be comma-separated numbers, "
                    f"got '{config.preset_concentrations}'."
                ) from exc
        return CCK8Options(
            control_group=config.preset_control_group,
            blank_group=config.preset_blank_group,
            readout=config.preset_readout,
            figure=config.preset_dose_figure,
            fit_ic50=config.preset_fit_ic50,
            concentrations=concentrations,
            fit_method=config.preset_fit_method.value,
            dose_box=config.preset_dose_box,
        )
    if preset_type == ExperimentPreset.ELISA:
        return ELISAOptions(
            control_group=config.preset_control_group,
            fit_result=cast(CurveFitResult | None, config.elisa_fit_result),
        )
    if preset_type == ExperimentPreset.LDH:
        return LDHOptions(
            control_group=config.preset_control_group,
            max_group=config.preset_max_group,
            blank_group=config.preset_blank_group,
        )
    if preset_type == ExperimentPreset.LUCIFERASE:
        return LuciferaseOptions(control_group=config.preset_control_group)
    if preset_type == ExperimentPreset.MIGRATION:
        return MigrationOptions(
            control_group=config.preset_control_group,
            readout=config.preset_count_readout,
        )
    return None


# Presets whose transform uses the first column when no control is chosen.
_FIRST_COLUMN_CONTROL = (
    ExperimentPreset.CCK8, ExperimentPreset.LDH, ExperimentPreset.LUCIFERASE,
    ExperimentPreset.MIGRATION,
)


def preset_config(
    df_wide: pd.DataFrame, config: PrismConfig, preset: BasePreset | None
) -> PrismConfig:
    """Return a copy of *config* with the preset's defaults filled in.

    Call after ``preset.transform``: the CCK-8 label depends on the readout
    the transform ran with. The caller's settings are never changed, so the
    same object can be reused for the next analysis.
    """
    if preset is None:
        return replace(config)
    changes: dict[str, Any] = {}
    if config.experiment_preset in _FIRST_COLUMN_CONTROL and not config.preset_control_group:
        # The preset uses the first column; the result tables name it.
        changes["preset_control_group"] = str(df_wide.columns[0])
    if config.y_label == "Value":
        changes["y_label"] = preset.default_y_label
    return replace(config, **changes)


def apply_preset(
    df_wide: pd.DataFrame, config: PrismConfig
) -> tuple[pd.DataFrame, BasePreset | None]:
    """Apply the configured experiment transform without host I/O."""
    preset = get_preset(config.experiment_preset)
    if preset is None:
        return df_wide, None
    options = build_preset_options(config)
    if options is None:
        raise ValueError(
            f"Missing options for preset {config.experiment_preset.value}."
        )
    return preset.transform(df_wide, options), preset


def _dose_response_info(
    config: PrismConfig, preset: BasePreset | None
) -> CCK8FitInfo | None:
    """What the dose-response figure draws, or None when it was not asked for."""
    if not isinstance(preset, CCK8Preset) or not config.preset_dose_figure.shows_curve:
        return None
    result = cast(Any, preset).last_result
    return CCK8FitInfo(
        concentrations=result.doses.concentrations,
        fit_params=result.fit_params,
        dose_col_names=result.doses.columns,
        unit=result.doses.unit,
        readout=config.preset_readout.value,
        show_ic50=config.preset_fit_ic50,
        ic50_text=result.ic50_text,
        style=2,
    )


def _interval_text(interval: tuple[float | None, float | None]) -> str:
    """'1.785 – 2.44'; an end the data do not determine reads 'not determined'."""
    return " – ".join("not determined" if end is None else f"{end:.4g}" for end in interval)


def _fit_table(preset: BasePreset | None, config: PrismConfig) -> list[list[Any]]:
    """Fit results for the sheet; empty unless a curve or IC50 was asked for."""
    if not isinstance(preset, CCK8Preset):
        return []
    result = cast(Any, preset).last_result
    if result is None or result.fit_params is None:
        return []
    params = result.fit_params
    three_pl = params["method"] == "three_pl"
    inhibition = config.preset_readout is ViabilityReadout.INHIBITION
    unit = f" ({result.doses.unit})" if result.doses.unit else ""
    rows: list[list[Any]] = [["Curve fit", ""]]
    if config.preset_fit_ic50:
        rows.append(
            [
                f"IC50{unit}",
                _json_cell(result.ic50)
                if result.ic50 is not None
                else result.ic50_text or "Not determined",
            ]
        )
        if result.ic50_95ci:
            rows.append([f"IC50 95% CI{unit}", _interval_text(result.ic50_95ci)])
        # The curve's midpoint: what GraphPad Prism's usual equation calls IC50
        if three_pl and result.midpoint is not None:
            rows.append([f"Relative IC50 (midpoint){unit}", _json_cell(result.midpoint)])
            if result.midpoint_95ci:
                rows.append(
                    [f"Relative IC50 95% CI{unit}", _interval_text(result.midpoint_95ci)]
                )
    # The plateau held fixed is the control's: 100 % viability, 0 % inhibition.
    fixed = "bottom = 0" if inhibition else "top = 100"
    rows.append(
        ["Fit method", f"3PL ({fixed})" if three_pl else "Log-linear interpolation"]
    )
    if result.r_squared is not None:
        rows.append(["R²", _json_cell(result.r_squared)])
    if three_pl and config.preset_dose_figure.shows_curve:
        # Plateaus on the plotted scale: inhibition mirrors viability.
        bottom, top = params["bottom"], params["top"]
        if inhibition:
            bottom, top = 100.0 - top, 100.0 - bottom
        rows += [["Bottom (%)", bottom], ["Top (%)", top], ["Hill slope", params["hill"]]]
    rows += [
        ["Control", config.preset_control_group],
        ["Blank", config.preset_blank_group or "none"],
    ]
    return rows


def dose_response_fit(preset: BasePreset | None, config: PrismConfig) -> dict[str, Any] | None:
    """The CCK-8 fit as plain numbers, the ones ``_fit_table`` writes to the sheet.

    None unless a curve or an IC50 was asked for. ``ic50`` is None when the
    tested doses do not reach 50 %; ``ic50_text`` then says on which side it
    lies (``">30"``), or is empty.
    """
    if not isinstance(preset, CCK8Preset):
        return None
    result = cast(Any, preset).last_result
    if result is None or result.fit_params is None:
        return None
    params = result.fit_params
    fit: dict[str, Any] = {
        "ic50": result.ic50,
        "ic50_text": result.ic50_text,
        "ic50_95ci": result.ic50_95ci,
        "unit": result.doses.unit,
        "method": params["method"],
        "r_squared": result.r_squared,
    }
    if params["method"] == "three_pl":
        bottom, top = params["bottom"], params["top"]
        if config.preset_readout is ViabilityReadout.INHIBITION:
            bottom, top = 100.0 - top, 100.0 - bottom
        fit |= {
            "relative_ic50": result.midpoint,
            "relative_ic50_95ci": result.midpoint_95ci,
            "bottom": bottom,
            "top": top,
            "hill": params["hill"],
        }
    return fit


def transform_dataframe(
    df_wide: pd.DataFrame, config: PrismConfig
) -> tuple[pd.DataFrame, BasePreset | None, PrismConfig]:
    """Clean, transform, and validate a wide DataFrame without host access.

    Also returns the settings to use from here on: a copy of *config* with
    the preset's defaults filled in (see :func:`preset_config`).
    """
    cleaned = DataHandler.clean(df_wide.copy())
    validate_analysis_frame(cleaned, config)
    transformed, preset = apply_preset(cleaned, config)
    DataHandler.validate(transformed)
    return transformed, preset, preset_config(cleaned, config, preset)


def _stats_input_frame(
    transformed: pd.DataFrame, preset: BasePreset | None
) -> pd.DataFrame:
    """Return the space in which hypothesis tests should run.

    For qPCR, fold-change values (2^-ΔΔCt) live on a nonlinear ratio scale,
    so the decision tree is evaluated on the linear log2 fold-change space
    (identically −ΔΔCt) instead — matching the Prism/ΔΔCt convention of
    testing on ΔCt and reporting 2^-ΔΔCt.  ``log2(2^-ΔΔCt) = -ΔΔCt`` holds
    exactly, so the log view can be recovered from the fold-change frame
    without extra preset state.
    """
    if isinstance(preset, QPCRPreset):
        values = np.log2(transformed.to_numpy(dtype=float))
        return pd.DataFrame(
            values, index=transformed.index, columns=transformed.columns
        )
    return transformed


def stats_input_frame(df_wide: pd.DataFrame, config: PrismConfig) -> pd.DataFrame:
    """Public config-based variant of :func:`_stats_input_frame`.

    Routes the dataframe through the same log-space gate as the private helper
    using the preset resolved from *config*.  Safe for non-qPCR configs — the
    isinstance gate in ``_stats_input_frame`` returns the frame unchanged.
    """
    return _stats_input_frame(df_wide, get_preset(config.experiment_preset))


# qPCR output-label alignment with the Excel line (PR #4): the statistics run
# on the log2 fold-change (−ΔΔCt) space, so qPCR writeback tables say so.
PROCESSED_DATA_SUFFIX = " (2^-ΔΔCt)"
PVALUE_LABEL = "p-value(−ΔΔCt)"


def qpcr_stats_table(stats_df: pd.DataFrame) -> pd.DataFrame:
    """Rename the generic ``p-value`` column for qPCR stats tables.

    Applies the R11 wording agreed for the Excel line; other columns are
    untouched, and frames without a ``p-value`` column pass through unchanged.
    """
    return stats_df.rename(columns={"p-value": PVALUE_LABEL})


def processed_data_suffix(config: PrismConfig) -> str:
    """Name the unit of processed data whose scale depends on the settings."""
    if config.experiment_preset is ExperimentPreset.QPCR:
        return PROCESSED_DATA_SUFFIX
    if config.experiment_preset is ExperimentPreset.CCK8:
        return (
            f" ({config.preset_readout.value.capitalize()} %; "
            f"Control: {config.preset_control_group}; "
            f"Blank: {config.preset_blank_group or 'none'})"
        )
    if config.experiment_preset is ExperimentPreset.LDH:
        return (
            f" (Cytotoxicity %; Spontaneous: {config.preset_control_group}; "
            f"Maximum: {config.preset_max_group})"
        )
    if config.experiment_preset is ExperimentPreset.LUCIFERASE:
        return f" (Firefly / Renilla; Control: {config.preset_control_group} = 1)"
    if config.experiment_preset is ExperimentPreset.MIGRATION:
        readout = config.preset_count_readout
        if readout is CountReadout.RELATIVE:
            return f" (% of {config.preset_control_group})"
        if readout is CountReadout.CLOSURE:
            return " (Wound closure %)"
    return ""


def _qpcr_title_suffix(preset: BasePreset | None) -> str:
    """Return the qPCR processed-data title suffix when ``preset`` is qPCR."""
    return PROCESSED_DATA_SUFFIX if isinstance(preset, QPCRPreset) else ""


def uses_superplot(config: PrismConfig) -> bool:
    """Whether this run reads a nested SuperPlot table."""
    if config.experiment_preset is ExperimentPreset.SUPERPLOT:
        return True
    return (
        config.experiment_preset is ExperimentPreset.MIGRATION
        and config.preset_aggregate_by_sample
    )


def _scale_migration_table(table: Any, config: PrismConfig) -> Any:
    """Apply the migration readout to every technical measurement."""
    from copy import deepcopy

    if config.preset_count_readout is CountReadout.CLOSURE:
        raise ValueError(
            "Wound closure counts one wound as n. Aggregate by sample "
            "for migration, invasion or colony counts, not for closure."
        )
    if config.preset_count_readout is CountReadout.COUNT:
        return table
    scaled = deepcopy(table)
    control = config.preset_control_group or scaled.groups[0]
    if control not in scaled.replicates:
        raise ValueError(f"Control group '{control}' not found in data columns: {scaled.groups}")
    values = [
        value
        for item in scaled.replicates[control]
        for value in item.values
    ]
    mean = float(np.mean(values)) if values else float("nan")
    if not np.isfinite(mean) or mean == 0:
        raise ValueError(f"Control '{control}' has a mean of zero; cannot express as percent.")
    for group in scaled.groups:
        for item in scaled.replicates[group]:
            item.values = [value / mean * 100.0 for value in item.values]
    return scaled


def analyze_superplot(
    rows: Sequence[Sequence[Any]], config: PrismConfig, *, plot: bool = True
) -> AnalysisResult:
    """Read a nested table, aggregate by biological replicate, then test and plot.

    *rows* is the user's table (header first). It is not rewritten.
    Migration with ``preset_aggregate_by_sample`` uses the same aggregation
    after the count readout; the default migration path is unchanged.
    """
    table = parse_superplot_table(rows, config)
    preset = get_preset(config.experiment_preset)
    if config.experiment_preset is ExperimentPreset.MIGRATION:
        fill_preset_groups(config, table.groups)
        table = _scale_migration_table(table, config)
        config = preset_config(
            pd.DataFrame({group: [0.0] for group in table.groups}), config, preset
        )
    if config.paired:
        table = keep_shared_bio(table, config)
    means, stats_result = analyze_superplot_table(table, config)
    means = attach_plot_data(means, table)
    config = replace(config, superplot_data=table)
    if not plot:
        return AnalysisResult(
            transformed_data=means,
            stats_result=stats_result,
            figure=None,
            render_config=config,
            preset=preset,
        )
    figure = PlotEngine(config).plot(means, stats_result)
    if config.export_path:
        export_figure(figure, config.export_path, config.export_dpi)
    return AnalysisResult(
        transformed_data=means,
        stats_result=stats_result,
        figure=figure,
        render_config=config,
        preset=preset,
    )


def analyze_dataframe(
    df_wide: pd.DataFrame, config: PrismConfig, *, plot: bool = True
) -> AnalysisResult:
    """Run the shared transform → stats → plot pipeline without host I/O.

    *config* is left unchanged; ``result.render_config`` holds the settings
    the figure was drawn with. With ``plot=False`` nothing is drawn or
    saved and ``result.figure`` is None; the numbers are the same.
    """
    transformed, preset, config = transform_dataframe(df_wide, config)
    curve_info = _dose_response_info(config, preset)
    if isinstance(preset, CCK8Preset):
        # With both figures the group comparison is primary and the curve extra.
        both = config.preset_dose_figure is DoseFigure.BOTH
        config.ic50_fit_info = None if both else curve_info

    stats_result = StatsEngine(config).analyze(_stats_input_frame(transformed, preset))
    if not plot:
        return AnalysisResult(
            transformed_data=transformed,
            stats_result=stats_result,
            figure=None,
            render_config=config,
            preset=preset,
        )
    figure = PlotEngine(config).plot(transformed, stats_result)
    if config.export_path:
        export_figure(figure, config.export_path, config.export_dpi)

    result = AnalysisResult(
        transformed_data=transformed,
        stats_result=stats_result,
        figure=figure,
        render_config=config,
        preset=preset,
    )
    if curve_info is not None and config.ic50_fit_info is None:
        curve_config = replace(config, ic50_fit_info=curve_info, export_path="")
        curve = PlotEngine(curve_config).plot(transformed, stats_result)
        result.extra_figures[DOSE_CURVE_SOURCE] = curve
        result.extra_render_configs[DOSE_CURVE_SOURCE] = curve_config
        if config.export_path:
            path = Path(config.export_path)
            export_figure(
                curve, str(path.with_stem(f"{path.stem}_2")), config.export_dpi
            )
    return result


def _grouped_tables(
    labels: pd.Series, frame: pd.DataFrame, config: PrismConfig
) -> tuple[pd.DataFrame, pd.DataFrame, BasePreset | None, PrismConfig]:
    """(table drawn, table tested, preset, settings) of a grouped chart.

    Without a preset the values are used as they are. With WB or qPCR each
    target becomes a cluster of fold changes against the reference; qPCR is
    tested on the log2 fold change as in the per-gene analysis.
    """
    kind = config.experiment_preset
    label_name = str(labels.name or "").strip()
    DataHandler.validate(frame)
    if kind is ExperimentPreset.NONE:
        table = grouped_frame(list(labels), frame, label_name)
        return table, table, None, config
    if kind not in (ExperimentPreset.WB, ExperimentPreset.QPCR):
        raise ValueError(
            "A grouped chart works without a preset and with the WB and qPCR "
            "presets. Set the preset to None, or untick the grouped chart."
        )
    word = "protein" if kind is ExperimentPreset.WB else "gene"
    if not uses_labeled_rows(labels, config):
        raise ValueError(
            f"A grouped chart with this preset needs \"Has reference {word}\": each "
            f"{word} is then one cluster. To plot the values as they are, set the "
            "preset to None."
        )
    preset = get_preset(kind)
    options = build_preset_options(config)
    if preset is None or options is None:
        raise ValueError("The selected preset does not support labeled data.")
    targets = cast(Any, preset).transform_labeled(labels, frame, options)
    if config.y_label == "Value":
        config = replace(config, y_label=preset.default_y_label)
    if len(targets) < 2:
        raise ValueError(
            f"A grouped chart needs at least 2 target {word}s besides the reference."
        )
    names: list[str] = []
    shown: list[pd.DataFrame] = []
    tested: list[pd.DataFrame] = []
    for name, transformed in targets:
        DataHandler.validate(transformed)
        names.extend([str(name)] * len(transformed))
        shown.append(transformed)
        tested.append(_stats_input_frame(transformed, preset))
    title = label_name or word.capitalize()
    table = grouped_frame(names, pd.concat(shown, ignore_index=True), title)
    stats_table = grouped_frame(names, pd.concat(tested, ignore_index=True), title)
    return table, stats_table, preset, config


def analyze_grouped_frame(
    labels: pd.Series, frame: pd.DataFrame, config: PrismConfig, *, plot: bool = True
) -> AnalysisResult:
    """A labeled table as one grouped chart: statistics, then the figure.

    ``result.transformed_data`` is the table the figure is drawn from: the
    label column first, then one column per series.
    """
    table, stats_table, preset, config = _grouped_tables(labels, frame, config)
    table, series_factor = with_swap(table, config)
    stats_table, _ = with_swap(stats_table, config)
    stats_result = analyze_grouped(stats_table, config, series_factor)
    figure = None
    if plot:
        figure = PlotEngine(config).plot(table, stats_result)
        if config.export_path:
            export_figure(figure, config.export_path, config.export_dpi)
    return AnalysisResult(
        transformed_data=table,
        stats_result=stats_result,
        figure=figure,
        render_config=config,
        preset=preset,
    )


def _grouped_stats_tables(
    stats_result: StatsResult, config: PrismConfig
) -> list[list[list[Any]]]:
    """The statistics of a grouped chart, as tables in the order written."""
    grouped = stats_result.grouped
    factor = grouped.cluster_factor
    tables: list[list[list[Any]]] = []

    def titled(title: str, frame: pd.DataFrame) -> None:
        if config.experiment_preset is ExperimentPreset.QPCR:
            frame = qpcr_stats_table(frame)
        tables.append([[title]])
        tables.append(dataframe_values(frame))

    if grouped.mode == "two_way":
        titled("Two-way ANOVA", grouped.anova_table())
    titled(f"Comparisons within each {factor}", grouped.within_table())
    if grouped.between:
        titled(f"Comparisons between {factor} levels", grouped.between_table())
    lettered = [item for item in grouped.within if item.letters]
    if lettered or (config.cluster_letters and grouped.between_letters):
        head = [factor, *grouped.series]
        between = config.cluster_letters and bool(grouped.between_letters)
        if between:
            head.append(f"{factor} letter")
        rows = []
        for item in grouped.within:
            row = [item.name, *(item.letters.get(name, "") for name in grouped.series)]
            if between:
                row.append(grouped.between_letters.get(item.name, ""))
            rows.append(row)
        tables.append([["Letters"]])
        tables.append([head, *rows])
    tables.append([list(row) for row in stats_result.summary])
    if grouped.mode == "per_cluster":
        for item in grouped.within:
            if item.summary:
                tables.append([[item.name], *[list(row) for row in item.summary]])
    return tables


def _json_cell(value: Any) -> Any:
    if pd.isna(value):
        return None
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def dataframe_values(frame: pd.DataFrame) -> list[list[Any]]:
    """Convert a DataFrame to JSON-safe header + row values."""
    return [frame.columns.tolist()] + [
        [_json_cell(value) for value in row]
        for row in frame.itertuples(index=False, name=None)
    ]


def _append_stats_summary(
    tables: list[TableWriteback],
    stats_result: StatsResult,
    row: int,
    column: int,
) -> int:
    """Add the test summary below the comparisons table; return the next row."""
    rows = [list(item) for item in stats_result.summary]
    if not rows:
        return row
    tables.append(TableWriteback(start_cell=cell_to_a1(row, column), values=rows))
    return row + len(rows) + 1


# Default row height the plans assume; hosts move the tables further down
# when their rows are shorter (see ImageWriteback.rows).
ROW_POINTS = 15.0


def picture_rows(figure: Figure) -> int:
    """Rows a figure covers at the default row height, plus one row of space."""
    return ceil(figure.get_size_inches()[1] * 72 / ROW_POINTS) + 1


def build_analysis_writeback_plan(
    result: AnalysisResult,
    *,
    start_row: int,
    start_column: int,
    image_name: str,
    include_processed_data: bool,
    processed_data_title: str = "Processed Data",
    curve_image_name: str = "XSTARS_Plot_Curve_1",
    processed_data: pd.DataFrame | None = None,
    extra_images: Sequence[tuple[str, str]] = (),
    lead_tables: Sequence[list[list[Any]]] = (),
) -> WritebackPlan:
    """Figures under the data, then the processed values, then the statistics.

    Uses ``result.render_config``, the settings the analysis ran with.
    *processed_data* replaces the transformed values in the processed table,
    e.g. ELISA concentrations with the values outside the standards marked.
    *extra_images* are (name, source key) pairs of further figures in
    ``result.extra_figures``, placed under the main one. *lead_tables*
    come between the figures and the statistics.
    """
    config = result.render_config
    shown = result.transformed_data if processed_data is None else processed_data
    processed_data_title += processed_data_suffix(config)
    tables: list[TableWriteback] = []
    images: list[ImageWriteback] = []
    current_row = start_row

    figures = [(image_name, "primary_figure", result.figure)]
    if DOSE_CURVE_SOURCE in result.extra_figures:
        figures.append(
            (curve_image_name, DOSE_CURVE_SOURCE, result.extra_figures[DOSE_CURVE_SOURCE])
        )
    figures.extend((name, key, result.extra_figures[key]) for name, key in extra_images)
    for name, key, figure in figures:
        rows = picture_rows(figure)
        images.append(
            ImageWriteback(
                anchor_cell=cell_to_a1(current_row, start_column),
                name=name,
                source_key=key,
                rows=rows,
            )
        )
        current_row += rows

    for values in lead_tables:
        width = max(len(line) for line in values)
        values = [[*line, *[None] * (width - len(line))] for line in values]
        tables.append(
            TableWriteback(start_cell=cell_to_a1(current_row, start_column), values=values)
        )
        current_row += len(values) + 1

    if include_processed_data and config.output_data:
        tables.append(
            TableWriteback(
                start_cell=cell_to_a1(current_row, start_column),
                values=[[processed_data_title]],
            )
        )
        current_row += 1
        tables.append(
            TableWriteback(
                start_cell=cell_to_a1(current_row, start_column),
                values=dataframe_values(shown),
            )
        )
        current_row += len(shown) + 2

    if config.output_stats and result.stats_result.grouped is not None:
        blocks = _grouped_stats_tables(result.stats_result, config)
        for index, values in enumerate(blocks):
            width = max(len(line) for line in values)
            values = [[*line, *[None] * (width - len(line))] for line in values]
            tables.append(
                TableWriteback(start_cell=cell_to_a1(current_row, start_column), values=values)
            )
            # A one-line title stands directly on its table.
            title = len(values) == 1 and index + 1 < len(blocks)
            current_row += len(values) + (0 if title else 1)
    elif config.output_stats:
        stats_frame = result.stats_result.to_dataframe()
        if config.experiment_preset is ExperimentPreset.QPCR:
            stats_frame = qpcr_stats_table(stats_frame)
        tables.append(
            TableWriteback(
                start_cell=cell_to_a1(current_row, start_column),
                values=dataframe_values(stats_frame),
            )
        )
        current_row += len(stats_frame) + 2
        current_row = _append_stats_summary(
            tables, result.stats_result, current_row, start_column
        )

    # A fit is only made on request, so it does not follow output_stats.
    fit_rows = _fit_table(result.preset, config)
    if fit_rows:
        tables.append(
            TableWriteback(
                start_cell=cell_to_a1(current_row, start_column),
                values=fit_rows,
            )
        )
        current_row += len(fit_rows) + 2

    plan = WritebackPlan(
        tables=tables,
        images=images,
        status_message=f"XSTARS: {result.stats_result.decision_path}",
    )
    notice = layout_notice(result.figure)
    if notice:
        plan.status_message += f" | {notice}"
    result.writeback_plan = plan
    return plan


def split_selection_labels(
    payload: SelectionPayload,
) -> tuple[pd.Series | None, pd.DataFrame]:
    """Split a mostly non-numeric first column from numeric selection data.

    This mirrors Excel's ``_read_selection_auto`` rule: the first data column
    is a label column only when more than half of its non-empty values fail
    numeric conversion. Rows whose numeric cells are all empty are removed from
    both outputs so labels remain aligned with their measurements.
    """
    return split_labels(payload.values)


def first_column_is_labels(column: pd.Series) -> bool:
    """Whether a first column is names rather than measurements.

    Empty cells are missing values, not labels, so a Blank column with one
    reading is still data. A column is labels when more than half of its
    non-empty cells fail numeric conversion.
    """
    nonempty: list[Any] = []
    for value in column:
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass
        if isinstance(value, str) and not value.strip():
            continue
        nonempty.append(value)
    if not nonempty:
        return False
    failed = sum(pd.isna(pd.to_numeric(value, errors="coerce")) for value in nonempty)
    return failed > len(nonempty) // 2


def split_labels(
    values: Sequence[Sequence[Any]],
) -> tuple[pd.Series | None, pd.DataFrame]:
    """:func:`split_selection_labels` for rows of cells, header row first."""
    headers = [str(value).strip() for value in values[0]]
    raw = pd.DataFrame(
        [list(row) for row in values[1:]], columns=pd.Index(headers, dtype=object)
    )
    if raw.empty:
        return None, DataHandler.clean(raw)

    first_column = pd.Series(raw.iloc[:, 0])
    if not first_column_is_labels(first_column):
        return None, DataHandler.clean(raw)

    labels = first_column.astype(str).str.strip()
    numeric = raw.iloc[:, 1:].copy()
    for column in numeric.columns:
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    valid = ~numeric.isna().all(axis=1)
    return (
        labels.loc[valid].reset_index(drop=True),
        numeric.loc[valid].reset_index(drop=True),
    )


def _analyze_labeled(
    labels: pd.Series,
    frame: pd.DataFrame,
    config: PrismConfig,
    *,
    start_row: int,
    start_column: int,
    plot: bool = True,
) -> LabeledAnalysisResult:
    """Run Excel-equivalent labeled WB/qPCR analysis and plan each target."""
    DataHandler.validate(frame)
    preset = get_preset(config.experiment_preset)
    options = build_preset_options(config)
    if preset is None or options is None or not hasattr(preset, "transform_labeled"):
        raise ValueError("The selected preset does not support labeled data.")

    target_frames = cast(Any, preset).transform_labeled(labels, frame, options)
    if config.y_label == "Value":
        config = replace(config, y_label=preset.default_y_label)

    targets: list[TargetAnalysisResult] = []
    tables: list[TableWriteback] = []
    images: list[ImageWriteback] = []
    current_row = start_row
    for index, (target_name, transformed) in enumerate(target_frames, start=1):
        DataHandler.validate(transformed)
        stats_result = StatsEngine(config).analyze(
            _stats_input_frame(transformed, preset)
        )
        render_config = replace(config, title=str(target_name), export_path="")
        if not plot:
            targets.append(TargetAnalysisResult(
                str(target_name), transformed, stats_result, None, render_config
            ))
            continue
        figure = PlotEngine(render_config).plot(transformed, stats_result)

        if config.export_path:
            path = Path(config.export_path)
            export_figure(
                figure,
                str(path.with_stem(f"{path.stem}_{index}")),
                config.export_dpi,
            )

        target = TargetAnalysisResult(
            name=str(target_name),
            transformed_data=transformed,
            stats_result=stats_result,
            figure=figure,
            render_config=render_config,
        )
        targets.append(target)

        # Each target: its figure, then its tables, under the data.
        width_inches, height_inches = figure.get_size_inches()
        rows = picture_rows(figure)
        images.append(
            ImageWriteback(
                anchor_cell=cell_to_a1(current_row, start_column),
                name=f"XSTARS_Plot_{target.name}",
                source_key=f"target_figure_{index}",
                width=width_inches * 72,
                height=height_inches * 72,
                rows=rows,
            )
        )
        current_row += rows

        if config.output_data:
            tables.append(
                TableWriteback(
                    start_cell=cell_to_a1(current_row, start_column),
                    values=[
                        [f"Processed Data — {target.name}{_qpcr_title_suffix(preset)}"]
                    ],
                )
            )
            current_row += 1
            tables.append(
                TableWriteback(
                    start_cell=cell_to_a1(current_row, start_column),
                    values=dataframe_values(transformed),
                )
            )
            current_row += len(transformed) + 2

        if config.output_stats:
            stats_frame = stats_result.to_dataframe()
            if isinstance(preset, QPCRPreset):
                stats_frame = qpcr_stats_table(stats_frame)
            tables.append(
                TableWriteback(
                    start_cell=cell_to_a1(current_row, start_column),
                    values=[[target.name]],
                )
            )
            current_row += 1
            tables.append(
                TableWriteback(
                    start_cell=cell_to_a1(current_row, start_column),
                    values=dataframe_values(stats_frame),
                )
            )
            current_row += len(stats_frame) + 2
            current_row = _append_stats_summary(
                tables, stats_result, current_row, start_column
            )

    preset_label, kind = (
        ("WB", "target")
        if config.experiment_preset is ExperimentPreset.WB
        else ("qPCR", "gene")
    )
    plan = WritebackPlan(
        tables=tables,
        images=images,
        status_message=(
            f"XSTARS: {preset_label} labeled mode — {len(targets)} {kind}(s) analyzed"
            f" · reference {labeled_reference(labels, config)}"
        ),
    )
    notices = list(dict.fromkeys(
        layout_notice(target.figure) for target in targets if target.figure is not None
    ))
    for notice in filter(None, notices):
        plan.status_message += f" | {notice}"
    return LabeledAnalysisResult(targets, preset, plan)


def analyze_survival_rows(
    rows: Sequence[Sequence[Any]],
    config: PrismConfig,
    *,
    output_start_cell: str,
    image_name: str = "XSTARS_Plot_1",
    plot: bool = True,
) -> AnalysisResult:
    """Kaplan–Meier of a long or Prism survival table, with a writeback plan."""
    from ..survival import run_survival

    # Survival is not an ExperimentPreset. A saved preset from the previous
    # analysis must not rename the subject table or the statistics columns.
    config = replace(config, experiment_preset=ExperimentPreset.NONE)
    config = with_fingerprint(config, rows)
    parsed, stats_result, figure, config = run_survival(rows, config, plot=plot)
    result = AnalysisResult(
        transformed_data=parsed.frame(),
        stats_result=stats_result,
        figure=figure,
        render_config=config,
    )
    if plot:
        row, column = parse_cell(output_start_cell)
        build_analysis_writeback_plan(
            result,
            start_row=row,
            start_column=column,
            image_name=image_name,
            include_processed_data=True,
            processed_data_title="Survival subjects",
        )
    return result


def analyze_survival_selection(
    payload: SelectionPayload,
    config: PrismConfig,
    *,
    output_start_cell: str,
    image_name: str = "XSTARS_Plot_1",
) -> AnalysisResult:
    """:func:`analyze_survival_rows` for a serialized WPS/Excel selection."""
    return analyze_survival_rows(
        payload.values,
        with_source(config, payload),
        output_start_cell=output_start_cell,
        image_name=image_name,
    )


def analyze_selection(
    payload: SelectionPayload,
    config: PrismConfig,
    *,
    output_start_cell: str,
    image_name: str = "XSTARS_Plot_1",
    include_processed_data: bool = False,
) -> AnalysisResult | LabeledAnalysisResult:
    """Analyze a serialized selection and return a host-neutral result."""
    config = with_source(config, payload)
    if uses_superplot(config):
        result = analyze_superplot(payload.values, config)
        row, column = parse_cell(output_start_cell)
        build_analysis_writeback_plan(
            result,
            start_row=row,
            start_column=column,
            image_name=image_name,
            include_processed_data=include_processed_data,
        )
        return result
    labels, frame = grouped_labels(*split_selection_labels(payload), config)
    return analyze_table(
        labels,
        frame,
        config,
        output_start_cell=output_start_cell,
        image_name=image_name,
        include_processed_data=include_processed_data,
    )


def analyze_table(
    labels: pd.Series | None,
    frame: pd.DataFrame,
    config: PrismConfig,
    *,
    output_start_cell: str,
    image_name: str = "XSTARS_Plot_1",
    include_processed_data: bool = False,
) -> AnalysisResult | LabeledAnalysisResult:
    """:func:`analyze_selection` for a table already split into labels and values."""
    row, column = parse_cell(output_start_cell)
    if uses_grouped_chart(labels, config):
        grouped = analyze_grouped_frame(cast(pd.Series, labels), frame, config)
        build_analysis_writeback_plan(
            grouped,
            start_row=row,
            start_column=column,
            image_name=image_name,
            include_processed_data=grouped.preset is not None,
        )
        return grouped
    if uses_labeled_rows(labels, config):
        return _analyze_labeled(
            labels,
            frame,
            config,
            start_row=row,
            start_column=column,
        )

    result = analyze_dataframe(frame, config)
    build_analysis_writeback_plan(
        result,
        start_row=row,
        start_column=column,
        image_name=image_name,
        include_processed_data=include_processed_data,
    )
    return result


def _curve_parameter_values(fit: CurveFitResult) -> list[list[Any]]:
    values: list[list[Any]] = [
        ["Method", fit.method],
        ["Equation", fit.equation_str],
        ["R²", _json_cell(fit.r_squared) if fit.r_squared is not None else "N/A"],
    ]
    values.extend([[str(key), _json_cell(value)] for key, value in fit.params.items()])
    return values


def plot_standard_curve(
    standard_data: pd.DataFrame,
    config: PrismConfig,
    *,
    fit_result: CurveFitResult | None = None,
) -> tuple[CurveFitResult, Any]:
    """Fit (or reuse a selected fit) and plot numeric wide standard data."""
    numeric = standard_data.copy()
    for column in numeric.columns:
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    numeric = numeric.dropna(how="all").reset_index(drop=True)
    conc, od = wide_to_conc_od(numeric)
    fit = fit_result or fit_standard_curve(
        conc, od, config.preset_elisa_fit_method,
        zero_standards=keeps_zero_standards(config.analysis_version),
    )

    look = look_for(config)
    with style_for(config):
        figure, axis = new_figure(resolve_figsize(config), dpi=config.dpi)
        axis.scatter(
            conc, od, color=config.palette[0], s=look.standard_point_area, zorder=5,
            label="Standards",
        )
        positive = conc[conc > 0]
        if fit.method == "linear" or len(positive) < 2:
            x_fit = np.linspace(conc.min(), conc.max() * 1.1, 200)
        else:
            x_fit = np.geomspace(positive.min() * 0.5, positive.max() * 1.5, 200)
        axis.plot(
            x_fit, fit.predict(x_fit), "-", color=config.palette[1], label=fit.method
        )
        if len(positive) >= 2 and positive.max() / positive.min() > 10:
            axis.set_xscale("log")
        axis.set_xlabel("Concentration")
        axis.set_ylabel("OD")
        title = "Standard Curve"
        if fit.r_squared is not None:
            title += f" (R² = {fit.r_squared:.4f})"
        axis.set_title(title)
        axis.legend(fontsize=look.legend_font_size)
        fit_canvas(figure, axis, config)
    attach(figure, curve_provenance(config, fit.method))
    return fit, figure


def loading_blocks(protocol: Any, table: Any) -> list[list[list[Any]]]:
    """The protein loading table as blocks of rows, written one under another.

    *protocol* is a ``xstars.protocol_file.ProtocolFile``, *table* the
    ``LoadingTable`` computed with its settings.
    """
    settings = protocol.settings
    head = [
        ["Protein Loading"],
        ["Protocol", protocol.name],
        ["Protocol code", protocol.code()],
        ["Aim", settings.describe()],
        ["Each sample", f"{table.target:g} µg/µL in {table.volume:g} µL"],
    ]
    head += [["Note", note] for note in table.notes]
    return [head, table.values()]


def standard_curve_selection(
    payload: SelectionPayload,
    config: PrismConfig,
    *,
    output_start_cell: str,
    image_name: str = "XSTARS_StdCurve_1",
    fit_result: CurveFitResult | None = None,
    sample_payload: SelectionPayload | None = None,
    loading: Any = None,
) -> StandardCurveResult:
    """Fit a standard curve and optionally back-calculate a sample selection."""
    frame = DataHandler.from_selection_payload(payload)
    if frame.shape[1] < 2:
        raise ValueError("Select at least two concentration columns.")
    config = with_source(config, payload)
    fit, figure = plot_standard_curve(frame, config, fit_result=fit_result)
    image_row, column = parse_cell(output_start_cell)
    image_rows = picture_rows(figure)
    row = image_row + image_rows  # the chart first, then the tables
    parameter_values = _curve_parameter_values(fit)
    tables = [
        TableWriteback(
            start_cell=cell_to_a1(row, column), values=[["Standard Curve Results"]]
        ),
        TableWriteback(start_cell=cell_to_a1(row + 1, column), values=parameter_values),
    ]
    current_row = row + len(parameter_values) + 2
    calculation: BackCalculation | None = None
    if sample_payload is not None:
        samples = DataHandler.from_selection_payload(sample_payload)
        calculation = back_calculate_frame(fit, samples)
        calculated = calculation.shown
        tables.extend(
            [
                TableWriteback(
                    start_cell=cell_to_a1(current_row, column),
                    values=[["Back-Calculated Concentrations"]],
                ),
                TableWriteback(
                    start_cell=cell_to_a1(current_row + 1, column),
                    values=dataframe_values(calculated),
                ),
            ]
        )
        current_row += len(calculated) + 3
        if loading is not None:
            from ..tools.protein_loading import loading_table

            table = loading_table(fit, samples, loading.settings)
            for block in loading_blocks(loading, table):
                width = max(len(line) for line in block)
                block = [[*line, *[None] * (width - len(line))] for line in block]
                tables.append(
                    TableWriteback(start_cell=cell_to_a1(current_row, column), values=block)
                )
                current_row += len(block) + 1
    plan = WritebackPlan(
        tables=tables,
        images=[
            ImageWriteback(
                anchor_cell=cell_to_a1(image_row, column),
                name=image_name,
                source_key="primary_figure",
                rows=image_rows,
            )
        ],
        status_message=(
            f"XSTARS: Standard curve fitted ({fit.method})"
            + ("; samples back-calculated" if sample_payload is not None else "")
            + ("; loading table made" if sample_payload is not None and loading is not None else "")
            + (f" | {calculation.note(statistics=False)}" if calculation and calculation.outside else "")
        ),
    )
    return StandardCurveResult(frame, fit, figure, plan)


def _elisa_standard_context(payload: SelectionPayload) -> str:
    """Return a bounded selection-shape and header preview for user errors."""
    received_rows = len(payload.values)
    received_columns = len(payload.values[0])
    headers = []
    for value in payload.values[0][:5]:
        compact = " ".join(str(value).split())
        headers.append(compact[:32] + ("…" if len(compact) > 32 else ""))
    preview = ", ".join(repr(header) for header in headers)
    if received_columns > 5:
        preview += f", …（共 {received_columns} 列）"
    return f"收到 {received_rows} 行 × {received_columns} 列；列头预览：[{preview}]"


def prepare_elisa_standard(
    standard_payload: SelectionPayload,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Validate an ELISA standard selection before opening the fit dialog."""
    standard_frame = DataHandler.from_selection_payload(standard_payload)
    standard_context = _elisa_standard_context(standard_payload)
    if standard_frame.shape[0] == 0:
        raise ContractError(
            ErrorCode.ANALYSIS_FAILED,
            f"标准品区域只包含 {standard_frame.shape[1]} 列表头、没有 OD 数据行——"
            f"请从浓度表头行开始框选并包含下方数据行（{standard_context}；清洗后有效数据 0 行）。",
        )
    if standard_frame.shape[1] < 2:
        raise ContractError(
            ErrorCode.ANALYSIS_FAILED,
            f"标准品区域的浓度数值列不足 2 列（实际 {standard_frame.shape[1]} 列；"
            f"{standard_context}）。请至少选择 2 个浓度列。",
        )
    try:
        conc, od = wide_to_conc_od(standard_frame)
    except ValueError as exc:
        if "cannot be parsed as a concentration" not in str(exc):
            raise
        raise ContractError(
            ErrorCode.ANALYSIS_FAILED,
            f"标准品区域的列头无法解析为浓度数值（{standard_context}）。"
            "请从浓度数值表头行开始选择，不要包含标题或说明文字。",
        ) from exc
    if len(conc) < 2:
        raise ContractError(
            ErrorCode.ANALYSIS_FAILED,
            f"标准曲线拟合至少需要 2 个有效数据点，实际收到 {len(conc)} 个（"
            f"标准品数据清洗后 {standard_frame.shape[0]} 行 × {standard_frame.shape[1]} 列；"
            f"{standard_context}）。",
        )
    return standard_frame, conc, od


def elisa_selections(
    standard_payload: SelectionPayload,
    sample_payload: SelectionPayload,
    config: PrismConfig,
    *,
    output_start_cell: str,
    image_name: str = "XSTARS_ELISA_1",
    fit_result: CurveFitResult | None = None,
    show_fit_curve: bool = False,
) -> AnalysisResult:
    """Fit standards then back-calculate and analyze a second sample selection."""
    standard_frame, conc, od = prepare_elisa_standard(standard_payload)
    fit = fit_result or fit_standard_curve(
        conc, od, config.preset_elisa_fit_method,
        zero_standards=keeps_zero_standards(config.analysis_version),
    )
    config = replace(
        config, experiment_preset=ExperimentPreset.ELISA, elisa_fit_result=fit
    )
    standard_config = with_source(config, standard_payload)
    config = with_source(config, sample_payload)
    sample_frame = DataHandler.from_selection_payload(sample_payload)
    preset = cast(ELISAPreset, get_preset(ExperimentPreset.ELISA))
    preset.last_result = None
    try:
        result = analyze_dataframe(sample_frame, config)
    except ValueError as exc:
        raise ValueError(_with_range_note(exc, preset)) from exc
    calculation = preset.last_result.back_calculation if preset.last_result else None
    row, column = parse_cell(output_start_cell)
    parameter_values = _curve_parameter_values(fit)
    if calculation is not None:
        parameter_values += calculation.range_rows()
    extra_images: list[tuple[str, str]] = []
    if show_fit_curve:
        _curve_fit, curve_figure = plot_standard_curve(
            standard_frame, standard_config, fit_result=fit
        )
        result.extra_figures["standard_curve_figure"] = curve_figure
        result.extra_render_data["standard_curve_figure"] = standard_frame
        extra_images.append(("XSTARS_ELISA_StdCurve_1", "standard_curve_figure"))
    build_analysis_writeback_plan(
        result,
        start_row=row,
        start_column=column,
        image_name=image_name,
        include_processed_data=True,
        processed_data_title="Back-Calculated Concentrations",
        processed_data=calculation.shown if calculation is not None else None,
        extra_images=extra_images,
        lead_tables=[[["Standard Curve Results"], *parameter_values]],
    )
    r2 = f", R²={fit.r_squared:.4f}" if fit.r_squared is not None else ""
    result.writeback_plan.status_message = (
        f"XSTARS: ELISA ({fit.method}{r2}) — {result.stats_result.decision_path}"
    )
    if calculation is not None and calculation.note():
        result.writeback_plan.status_message += f" | {calculation.note()}"
    return result


def _with_range_note(exc: ValueError, preset: ELISAPreset) -> str:
    """Say when too few values are left because samples fell outside the standards."""
    calculation = preset.last_result.back_calculation if preset.last_result else None
    if calculation is None or not calculation.outside:
        return str(exc)
    return f"{exc} {calculation.note().capitalize()}."


def reshape_selection(
    payload: SelectionPayload,
    choice: ReshapeChoice,
    *,
    output_start_cell: str,
) -> TransformResult:
    """Long ↔ wide (Transform Data, from 1.8): the reshaped table under a title.

    Long tables can be longer than one writeback table allows, so the rows go
    out in pieces that sit one under another.
    """
    table = reshape_table(payload.values, choice)
    row, column = parse_cell(output_start_cell)
    tables = [TableWriteback(start_cell=cell_to_a1(row, column), values=[[reshape_title(choice)]])]
    step = MAX_SELECTION_ROWS
    for first in range(0, len(table), step):
        tables.append(
            TableWriteback(
                start_cell=cell_to_a1(row + 1 + first, column),
                values=table[first:first + step],
            )
        )
    shape = "wide" if choice.mode == LONG_TO_WIDE else "long"
    return TransformResult(
        transformed_data=pd.DataFrame(table[1:], columns=pd.Index(table[0], dtype=object)),
        writeback_plan=WritebackPlan(
            tables=tables,
            status_message=(
                f"XSTARS: Transform data — {shape} table written "
                f"({len(table) - 1} rows × {len(table[0])} columns)"
            ),
        ),
    )


def transform_selection(
    payload: SelectionPayload,
    config: PrismConfig,
    *,
    output_start_cell: str,
    title: str = "Processed Data",
    include_stats: bool = False,
) -> TransformResult:
    """Apply a preset only, including Excel-equivalent labeled/stat outputs."""
    labels, frame = split_selection_labels(payload)
    row, column = parse_cell(output_start_cell)
    if uses_labeled_rows(labels, config):
        DataHandler.validate(frame)
        preset = get_preset(config.experiment_preset)
        options = build_preset_options(config)
        if (
            preset is None
            or options is None
            or not hasattr(preset, "transform_labeled")
        ):
            raise ValueError("The selected preset does not support labeled data.")
        target_data = list(cast(Any, preset).transform_labeled(labels, frame, options))
        if not target_data:
            raise ValueError("Labeled transform produced no target data.")
        tables: list[TableWriteback] = []
        current_row = row
        for target_name, transformed in target_data:
            tables.extend(
                [
                    TableWriteback(
                        start_cell=cell_to_a1(current_row, column),
                        values=[
                            [
                                f"Processed Data — {target_name}{_qpcr_title_suffix(preset)}"
                            ]
                        ],
                    ),
                    TableWriteback(
                        start_cell=cell_to_a1(current_row + 1, column),
                        values=dataframe_values(transformed),
                    ),
                ]
            )
            current_row += len(transformed) + 3
            if include_stats:
                stats = (
                    StatsEngine(config)
                    .analyze(_stats_input_frame(transformed, preset))
                    .to_dataframe()
                )
                if isinstance(preset, QPCRPreset):
                    stats = qpcr_stats_table(stats)
                tables.extend(
                    [
                        TableWriteback(
                            start_cell=cell_to_a1(current_row, column),
                            values=[[f"Statistics — {target_name}"]],
                        ),
                        TableWriteback(
                            start_cell=cell_to_a1(current_row + 1, column),
                            values=dataframe_values(stats),
                        ),
                    ]
                )
                current_row += len(stats) + 3
        normalized_targets = [(str(name), data) for name, data in target_data]
        return TransformResult(
            transformed_data=normalized_targets[0][1],
            target_data=normalized_targets,
            writeback_plan=WritebackPlan(
                tables=tables,
                status_message=(
                    f"XSTARS: Transform data — {len(normalized_targets)} target(s) processed"
                ),
            ),
        )

    transformed, preset, config = transform_dataframe(frame, config)
    title += processed_data_suffix(config)
    tables = []
    current_row = row
    tables.extend(
        [
            TableWriteback(
                start_cell=cell_to_a1(current_row, column), values=[[title]]
            ),
            TableWriteback(
                start_cell=cell_to_a1(current_row + 1, column),
                values=dataframe_values(transformed),
            ),
        ]
    )
    current_row += len(transformed) + 3
    if include_stats:
        stats = (
            StatsEngine(config)
            .analyze(_stats_input_frame(transformed, preset))
            .to_dataframe()
        )
        if isinstance(preset, QPCRPreset):
            stats = qpcr_stats_table(stats)
        tables.append(
            TableWriteback(
                start_cell=cell_to_a1(current_row, column),
                values=dataframe_values(stats),
            )
        )
        current_row += len(stats) + 2
    suffix = " with statistics" if include_stats else ""
    return TransformResult(
        transformed_data=transformed,
        writeback_plan=WritebackPlan(
            tables=tables,
            status_message=f"XSTARS: Transform data — data written{suffix}",
        ),
    )
