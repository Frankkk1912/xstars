"""Tkinter settings dialog for XSTARS (ttkbootstrap modernized)."""

# The optional ttkbootstrap branch and tkinter's dynamic widget keyword API are
# intentionally runtime-checked; static stubs cannot model the shared surface.
# pyright: reportMissingImports=false
# pyright: reportPossiblyUnboundVariable=false
# pyright: reportArgumentType=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportCallIssue=false
# pyright: reportAssignmentType=false

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from tkinter import filedialog, messagebox
from typing import Any

try:
    import ttkbootstrap as ttkb
    from ttkbootstrap.constants import *  # noqa: F403
    try:
        from ttkbootstrap.widgets.scrolled import ScrolledFrame
    except ImportError:
        from ttkbootstrap.scrolled import ScrolledFrame
    HAS_TTKB = True
except ImportError:
    HAS_TTKB = False

from .config import (
    FIGURE_PALETTES,
    MIN_BOX_WELLS,
    PALETTE_LABELS,
    GROUPED_STATS_LABELS,
    POSTHOC_LABELS,
    AnnotationFormat,
    ChartType,
    ComparisonMode,
    CountReadout,
    DATA_TYPE_LABELS,
    DataType,
    DoseAxisScale,
    DoseFigure,
    ErrorBarType,
    ExperimentPreset,
    FigureSize,
    FigureStyle,
    FitMethod,
    GroupedStats,
    JournalPalette,
    PalettePreset,
    PostHoc,
    PrismConfig,
    SuperplotTest,
    TechAggregate,
    QPCRErrorSpace,
    WBNormalize,
    StatsMethod,
    ViabilityReadout,
    posthoc_choices,
)
from .control import find_control_group, is_control_name
from .last_run import save_last_run
from .presets.reference import find_reference
from .tools import reshape
from .tools.concentration import DoseHeaders, parse_dose_headers
from .update_check import notice as update_notice
from .update_check import start_background_check

_DATA_TYPE_BY_LABEL = {label: data_type for data_type, label in DATA_TYPE_LABELS.items()}
_POSTHOC_BY_LABEL = {label: posthoc for posthoc, label in POSTHOC_LABELS.items()}
_GROUPED_STATS_BY_LABEL = {label: mode for mode, label in GROUPED_STATS_LABELS.items()}


def method_labels(
    paired: bool, groups: int, ordinal: bool, log_ratios: bool = False,
) -> dict[StatsMethod, str]:
    """Test choices named by the test they run; Auto names the one it picks.

    Paired tests work on the differences, so one parametric choice is enough
    (stored as WELCH). *ordinal*: Auto runs the rank test. *log_ratios*:
    WB with one experiment per row, tested as log ratios (the ratio paired t-test).
    """
    many = groups != 2
    if paired:
        two = "Ratio paired t-test" if log_ratios else "Paired t-test"
        parametric = {
            StatsMethod.WELCH: "Repeated-measures ANOVA" if many else two,
        }
        rank = "Friedman" if many else "Wilcoxon"
        auto = rank if ordinal else parametric[StatsMethod.WELCH]
    else:
        parametric = {
            StatsMethod.EQUAL_VARIANCE: "One-way ANOVA" if many else "Unpaired t-test",
            StatsMethod.WELCH: "Welch's ANOVA" if many else "Welch's t-test",
        }
        rank = "Kruskal-Wallis" if many else "Mann-Whitney"
        auto = rank if ordinal else parametric[StatsMethod.EQUAL_VARIANCE]
    return {StatsMethod.AUTO: f"Auto ({auto})", **parametric, StatsMethod.NONPARAMETRIC: rank}


READOUT_LABELS = {
    "Viability (%)": ViabilityReadout.VIABILITY,
    "Inhibition (%)": ViabilityReadout.INHIBITION,
}


def _readout_label(readout: ViabilityReadout) -> str:
    return next(label for label, value in READOUT_LABELS.items() if value is readout)


# The preset list, in the order the dropdown shows it
PRESET_LABELS = {
    ExperimentPreset.NONE: "None",
    ExperimentPreset.WB: "Western Blot",
    ExperimentPreset.QPCR: "qPCR",
    ExperimentPreset.CCK8: "Viability / Inhibition",
    ExperimentPreset.ELISA: "ELISA",
    ExperimentPreset.LDH: "LDH Cytotoxicity",
    ExperimentPreset.LUCIFERASE: "Dual Luciferase",
    ExperimentPreset.MIGRATION: "Migration / Invasion / Colony",
    ExperimentPreset.SUPERPLOT: "IF / IHC SuperPlot",
}

COUNT_READOUT_LABELS = {
    "Count (as entered)": CountReadout.COUNT,
    "% of control": CountReadout.RELATIVE,
    "Wound closure (%)": CountReadout.CLOSURE,
}

def _count_readout_label(readout: CountReadout) -> str:
    return next(label for label, value in COUNT_READOUT_LABELS.items() if value is readout)


class SimplePresetControls:
    """The settings of the LDH, dual luciferase and migration presets (1.8).

    Shared by the settings window and Transform Data. Each preset has its
    own frame; the caller packs the one that is chosen.
    """

    def __init__(self, ttk, parent, config: PrismConfig, group_names: list[str],
                 guess_control: Callable[[], str], guess_blank: Callable[[], str]):
        from .presets.ldh import guess_max_group, guess_spontaneous_group

        self.group_names = list(group_names)
        self._guess_control = guess_control
        self._guess_blank = guess_blank
        self._guess_max = lambda: guess_max_group(self.group_names)
        self._guess_spontaneous = (
            lambda: guess_spontaneous_group(self.group_names) or guess_control()
        )
        preset = config.experiment_preset

        def chosen(name: str, kind: ExperimentPreset, guess: Callable[[], str]) -> str:
            return name if name and preset is kind else guess()

        def combo(frame, label: str, value: str, choices: list[str]):
            ttk.Label(frame, text=label).pack(anchor="w", padx=8)
            var = tk.StringVar(value=value)
            box = ttk.Combobox(frame, textvariable=var, values=choices,
                               state="readonly", width=24)
            box.pack(fill="x", padx=8, pady=2)
            return var, box

        names = self.group_names
        # LDH
        self.ldh_frame = ttk.Frame(parent)
        self.ldh_control_var, self.ldh_control_combo = combo(
            self.ldh_frame, "Spontaneous release:",
            chosen(config.preset_control_group, ExperimentPreset.LDH, self._guess_spontaneous),
            names,
        )
        self.ldh_max_var, self.ldh_max_combo = combo(
            self.ldh_frame, "Maximum release:",
            chosen(config.preset_max_group, ExperimentPreset.LDH, self._guess_max), names,
        )
        self.ldh_blank_var, self.ldh_blank_combo = combo(
            self.ldh_frame, "Blank:",
            chosen(config.preset_blank_group, ExperimentPreset.LDH, guess_blank) or "(none)",
            ["(none)"] + names,
        )
        # Dual luciferase
        self.luciferase_frame = ttk.Frame(parent)
        self.luciferase_control_var, self.luciferase_control_combo = combo(
            self.luciferase_frame, "Control group:",
            chosen(config.preset_control_group, ExperimentPreset.LUCIFERASE, guess_control),
            names,
        )
        # Migration / invasion / colony
        self.migration_frame = ttk.Frame(parent)
        self.migration_control_var, self.migration_control_combo = combo(
            self.migration_frame, "Control group:",
            chosen(config.preset_control_group, ExperimentPreset.MIGRATION, guess_control),
            names,
        )
        self.migration_readout_var, _ = combo(
            self.migration_frame, "Readout:",
            _count_readout_label(config.preset_count_readout),
            list(COUNT_READOUT_LABELS),
        )
        self.migration_sample_var = tk.BooleanVar(value=config.preset_aggregate_by_sample)
        ttk.Checkbutton(
            self.migration_frame,
            text="Average fields that share a sample ID (SuperPlot)",
            variable=self.migration_sample_var,
        ).pack(anchor="w", padx=8, pady=2)

    def frames(self) -> dict[str, Any]:
        return {
            ExperimentPreset.LDH.value: self.ldh_frame,
            ExperimentPreset.LUCIFERASE.value: self.luciferase_frame,
            ExperimentPreset.MIGRATION.value: self.migration_frame,
        }

    def control_var(self, preset: str):
        """The control-group variable of *preset*, or None."""
        return {
            ExperimentPreset.LDH.value: self.ldh_control_var,
            ExperimentPreset.LUCIFERASE.value: self.luciferase_control_var,
            ExperimentPreset.MIGRATION.value: self.migration_control_var,
        }.get(preset)

    def control_combos(self) -> tuple[Any, ...]:
        return (self.ldh_control_combo, self.luciferase_control_combo,
                self.migration_control_combo)

    def readout(self) -> CountReadout:
        return COUNT_READOUT_LABELS[self.migration_readout_var.get()]

    def set_groups(self, names: list[str]) -> None:
        """Offer the groups of a new selection; keep choices that still exist."""
        changed = list(names) != self.group_names
        self.group_names = list(names)
        for var, box, guess in (
            (self.ldh_control_var, self.ldh_control_combo, self._guess_spontaneous),
            (self.ldh_max_var, self.ldh_max_combo, self._guess_max),
            (self.luciferase_control_var, self.luciferase_control_combo, self._guess_control),
            (self.migration_control_var, self.migration_control_combo, self._guess_control),
        ):
            box.configure(values=self.group_names)
            if var.get() not in self.group_names:
                var.set(guess())
        blanks = ["(none)"] + self.group_names
        self.ldh_blank_combo.configure(values=blanks)
        blank = self.ldh_blank_var.get()
        if blank not in blanks or (changed and blank == "(none)"):
            self.ldh_blank_var.set(self._guess_blank() or "(none)")

    def fields(self, preset: str) -> dict[str, Any]:
        """The PrismConfig preset fields these controls set for *preset*."""
        if preset == ExperimentPreset.LDH.value:
            blank = self.ldh_blank_var.get()
            return {
                "preset_control_group": self.ldh_control_var.get(),
                "preset_max_group": self.ldh_max_var.get(),
                "preset_blank_group": "" if blank == "(none)" else blank,
            }
        if preset == ExperimentPreset.LUCIFERASE.value:
            return {"preset_control_group": self.luciferase_control_var.get()}
        if preset == ExperimentPreset.MIGRATION.value:
            return {
                "preset_control_group": self.migration_control_var.get(),
                "preset_count_readout": self.readout(),
                "preset_aggregate_by_sample": bool(self.migration_sample_var.get()),
            }
        return {}


@dataclass
class SelectionSummary:
    """Host-independent summary; payload belongs to the selection provider."""

    group_names: list[str]
    group_sizes: dict[str, int]
    label: str
    has_label_column: bool
    payload: Any
    # Labels in the first column (protein / gene names), in sheet order.
    row_labels: list[str] = field(default_factory=list)
    # The values look like scores (see xstars.data_type)
    looks_ordinal: bool = False
    # The same selection with its first column of numbers (days, doses) read
    # as cluster names, which a grouped chart does; None when it cannot be.
    numeric_clusters: SelectionSummary | None = None
    # SuperPlot: original selection, layout, and whether Nested is suggested.
    raw_rows: list[list[Any]] | None = None
    nested_suggested: bool = False
    column_names: list[str] = field(default_factory=list)
    table_layout: str = ""


def selection_banner(groups: list[str], sizes: dict[str, int], label: str | None) -> str:
    if not groups:
        return "No data range detected. Please select data."
    text = "  |  ".join(f"{g}: n={sizes.get(g, 0)}" for g in groups)
    return f"{text} · range {label}" if label else text


def _ttk_module() -> Any:
    if HAS_TTKB:
        return ttkb
    from tkinter import ttk

    return ttk


class ThemeControls:
    """The Style, Size and Palette settings, shared by the settings windows."""

    def __init__(
        self, ttk: Any, parent: Any, config: PrismConfig, pad: dict, points_parent: Any,
    ) -> None:
        self.style = tk.StringVar(value=config.figure_style.value)
        self.frame = tk.BooleanVar(value=config.frame)
        self.feet = tk.BooleanVar(value=config.bracket_feet)
        self.points = tk.BooleanVar(value=config.show_points)
        self.size = tk.StringVar(value=config.figure_size.value)
        self.palette = tk.StringVar(value=config.journal_palette.value)

        style_frame = ttk.Labelframe(parent, text="Style", padding=6)
        style_frame.pack(fill="x", **pad)
        row = ttk.Frame(style_frame)
        row.pack(fill="x")
        for style, label in (
            (FigureStyle.TINT, "Tint"),
            (FigureStyle.OPEN, "Open"),
            (FigureStyle.SOLID, "Solid"),
        ):
            ttk.Radiobutton(
                row, text=label, variable=self.style, value=style.value,
            ).pack(side="left", padx=8)
        checks = ttk.Frame(style_frame)
        checks.pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(checks, text="Frame", variable=self.frame).pack(side="left", padx=8)
        ttk.Checkbutton(checks, text="Bracket feet", variable=self.feet).pack(
            side="left", padx=8
        )
        # Data points sit with the chart type, on the Figure tab.
        ttk.Checkbutton(points_parent, text="Data points", variable=self.points).pack(
            anchor="w", padx=8, pady=(4, 0)
        )

        size_frame = ttk.Labelframe(parent, text="Size", padding=6)
        size_frame.pack(fill="x", **pad)
        row = ttk.Frame(size_frame)
        row.pack(fill="x")
        for size, label in (
            (FigureSize.PAPER, "Paper"),
            (FigureSize.STANDARD, "Standard"),
            (FigureSize.SLIDES, "Slides"),
        ):
            ttk.Radiobutton(
                row, text=label, variable=self.size, value=size.value,
            ).pack(side="left", padx=8)

        palette_frame = ttk.Labelframe(parent, text="Palette", padding=6)
        palette_frame.pack(fill="x", **pad)
        rows = (ttk.Frame(palette_frame), ttk.Frame(palette_frame))
        rows[0].pack(fill="x")
        rows[1].pack(fill="x", pady=(2, 0))
        for i, palette in enumerate(FIGURE_PALETTES):
            ttk.Radiobutton(
                rows[i // 3], text=PALETTE_LABELS[palette],
                variable=self.palette, value=palette.value,
            ).pack(side="left", padx=8)

    def reset(self, defaults: PrismConfig) -> None:
        self.style.set(defaults.figure_style.value)
        self.frame.set(defaults.frame)
        self.feet.set(defaults.bracket_feet)
        self.points.set(defaults.show_points)
        self.size.set(defaults.figure_size.value)
        self.palette.set(defaults.journal_palette.value)

    def fields(self, config: PrismConfig) -> dict[str, Any]:
        """PrismConfig fields for the choices, keeping *config*'s older ones.

        The base theme, journal typography, color style and canvas settings
        are no longer shown: figures made before 1.6 still use them, so they
        are kept as they were.
        """
        from .styles import get_palette

        palette = JournalPalette(self.palette.get())
        return {
            "figure_style": FigureStyle(self.style.get()),
            "frame": self.frame.get(),
            "bracket_feet": self.feet.get(),
            "show_points": self.points.get(),
            "figure_size": FigureSize(self.size.get()),
            "journal_palette": palette,
            "palette_preset": PalettePreset.DEFAULT,
            "palette": get_palette(PalettePreset.DEFAULT, palette),
            "journal_preset": config.journal_preset,
            "base_theme": config.base_theme,
            "canvas_mode": config.canvas_mode,
            "bar_width": config.bar_width,
            "y_axis_scale": config.y_axis_scale,
        }


class SettingsDialog:
    """Modal dialog that lets the user tweak analysis settings.

    Returns an updated ``PrismConfig`` when the user clicks OK,
    or ``None`` if cancelled. WPS can disable file export while retaining the
    Excel default by passing ``hide_file_export=True``.
    """

    def __init__(
        self,
        group_names: list[str],
        group_sizes: dict[str, int],
        base_config: PrismConfig | None = None,
        hide_file_export: bool = False,
        *,
        selection_label: str | None = None,
        request_selection: Callable[[], SelectionSummary | None] | None = None,
        row_labels: list[str] | None = None,
        looks_ordinal: bool = False,
        numeric_clusters: SelectionSummary | None = None,
        raw_rows: list[list[Any]] | None = None,
        nested_suggested: bool = False,
        column_names: list[str] | None = None,
        table_layout: str = "",
    ) -> None:
        self.group_names = group_names
        self.group_sizes = group_sizes
        self.looks_ordinal = looks_ordinal
        self.nested_suggested = nested_suggested
        self._nested_chosen = False
        self.raw_rows = [list(row) for row in raw_rows] if raw_rows else None
        self.column_names = list(column_names or [])
        self.table_layout = table_layout
        self.convert_long_table = False
        self.row_labels = list(dict.fromkeys(row_labels or []))
        # How the selection reads as a grouped chart when its first column
        # holds numbers, and what is shown again when the chart is unticked.
        self._numeric_clusters = numeric_clusters
        self._plain_groups: SelectionSummary | None = None
        self.selection_label = selection_label
        self.request_selection = request_selection
        self.selected_payload: Any = None
        self._closed = False
        self._data_control_states: dict[Any, str] = {}
        self._data_selected_tab: str | None = None
        self.hide_file_export = hide_file_export
        # Load persisted settings as defaults, then overlay any explicit base_config
        saved = PrismConfig.load()
        if base_config is not None:
            self.config = base_config
        else:
            self.config = saved
        self.result: PrismConfig | None = None
        self._hidden_pairs: set[frozenset[str]] = {
            frozenset(pair) for pair in self.config.hidden_comparisons
        }

    def show(self) -> PrismConfig | None:
        """Display the dialog and block until closed. Returns config or None."""
        if HAS_TTKB:
            self._root = ttkb.Window(title="XSTARS Settings", themename="cosmo")
            preferred = (640, 780)
        else:
            self._root = tk.Tk()
            self._root.title("XSTARS Settings")
            preferred = (560, 700)
        self._build_ui()
        self._notebook.update_idletasks()
        # Narrower than the tab row would cut tabs off (wider at high scaling).
        fit_window_to_screen(
            self._root, *preferred, min_width=self._notebook.winfo_reqwidth() + 40
        )
        self._root.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self._root.grab_set()
        self._root.mainloop()
        return self.result

    # ------------------------------------------------------------------
    # UI building
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = self._root
        pad = {"padx": 10, "pady": 5}

        if HAS_TTKB:
            ttk = ttkb
        else:
            from tkinter import ttk as ttk

        # --- Data summary banner ---
        summary_frame = ttk.Labelframe(root, text="Detected Data", padding=8)
        summary_frame.pack(fill="x", **pad)
        self._summary_label = ttk.Label(
            summary_frame,
            text=selection_banner(self.group_names, self.group_sizes, self.selection_label),
            wraplength=540,
        )
        self._summary_label.pack(anchor="w")
        if self.request_selection is not None:
            self._selection_button = ttk.Button(
                summary_frame, text="Select Data…", command=self._on_select_data,
            )
            self._selection_button.pack(anchor="w", pady=(4, 0))

        # --- Notebook (tabs) ---
        if HAS_TTKB:
            notebook = ttkb.Notebook(root, bootstyle="primary")
        else:
            notebook = ttk.Notebook(root)
        notebook.pack(fill="both", expand=True, **pad)

        # ===================== Figure tab =====================
        # Chart content: type, error bars, annotations, title and axis label.
        general_tab, general_frame = self._make_scrollable(notebook)

        # -- Chart type --
        chart_frame = ttk.Labelframe(general_frame, text="Chart Type", padding=6)
        chart_frame.pack(fill="x", **pad)
        self._chart_var = tk.StringVar(value=self.config.chart_type.value)
        chart_labels = {
            ChartType.BAR_SCATTER: "Bar",
            ChartType.VIOLIN: "Violin",
            ChartType.BOX: "Box",
            ChartType.LINE: "Line",
        }
        row = ttk.Frame(chart_frame)
        row.pack(fill="x")
        self._chart_radios = []
        for ct in ChartType:
            rb = ttk.Radiobutton(
                row, text=chart_labels[ct],
                variable=self._chart_var, value=ct.value,
            )
            rb.pack(side="left", padx=8)
            self._chart_radios.append(rb)

        # -- Grouped chart (from 1.8): a label column makes clusters --
        grouped_frame = ttk.Labelframe(general_frame, text="Grouped Chart", padding=6)
        grouped_frame.pack(fill="x", **pad)
        self._grouped_var = tk.BooleanVar(value=self.config.grouped_chart)
        self._grouped_check = ttk.Checkbutton(
            grouped_frame, variable=self._grouped_var, command=self._on_grouped_toggle,
            text="One chart, first column = clusters",
        )
        self._grouped_check.pack(anchor="w", padx=8)
        grouped_row = ttk.Frame(grouped_frame)
        grouped_row.pack(fill="x", padx=8, pady=(4, 0))
        ttk.Label(grouped_row, text="Statistics").pack(side="left")
        self._grouped_stats_var = tk.StringVar(
            value=GROUPED_STATS_LABELS[self.config.grouped_stats]
        )
        self._grouped_stats_combo = ttk.Combobox(
            grouped_row, textvariable=self._grouped_stats_var, state="readonly", width=24,
            values=list(GROUPED_STATS_LABELS.values()),
        )
        self._grouped_stats_combo.pack(side="left", padx=(8, 0))
        self._grouped_stats_combo.bind(
            "<<ComboboxSelected>>", lambda _event: self._sync_grouped(), add="+",
        )
        self._swap_var = tk.BooleanVar(value=self.config.swap_factors)
        self._swap_check = ttk.Checkbutton(
            grouped_frame, text="Swap rows and columns",
            variable=self._swap_var, command=self._sync_grouped,
        )
        self._swap_check.pack(anchor="w", padx=8, pady=(4, 0))
        self._cluster_letters_var = tk.BooleanVar(value=self.config.cluster_letters)
        self._cluster_letters_check = ttk.Checkbutton(
            grouped_frame, text="Letters between clusters (A, B)",
            variable=self._cluster_letters_var,
        )
        self._cluster_letters_check.pack(anchor="w", padx=8, pady=(2, 0))

        # -- Error bars --
        eb_frame = ttk.Labelframe(general_frame, text="Error Bars", padding=6)
        eb_frame.pack(fill="x", **pad)
        self._eb_var = tk.StringVar(value=self.config.error_bar.value)
        eb_row = ttk.Frame(eb_frame)
        eb_row.pack(fill="x")
        for eb in ErrorBarType:
            label = {"sem": "SEM", "sd": "SD", "ci95": "95% CI"}[eb.value]
            ttk.Radiobutton(
                eb_row, text=label, variable=self._eb_var, value=eb.value,
            ).pack(side="left", padx=8)

        space_row = ttk.Frame(eb_frame)
        space_row.pack(fill="x", pady=(6, 0))
        ttk.Label(space_row, text="Space:").pack(side="left", padx=(8, 0))
        self._error_space_labels = {
            "Arithmetic": "linear",
            "Geometric (log2)": "log",
        }
        self._error_space_rev = {v: k for k, v in self._error_space_labels.items()}
        initial_space = (
            self.config.preset_qpcr_error_space.value
            if self.config.experiment_preset is ExperimentPreset.QPCR
            else QPCRErrorSpace.LINEAR.value
        )
        self._error_space_var = tk.StringVar(
            value=self._error_space_rev.get(initial_space, "Arithmetic")
        )
        self._error_space_combo = ttk.Combobox(
            space_row,
            textvariable=self._error_space_var,
            values=list(self._error_space_labels),
            state="disabled",
            width=22,
        )
        self._error_space_combo.pack(side="left", padx=(8, 0))
        self._data_control_states[self._error_space_combo] = "disabled"

        # ===================== Statistics tab =====================
        stats_tab, stats_frame = self._make_scrollable(notebook)

        # -- Annotation Format --
        annot_frame = ttk.Labelframe(stats_frame, text="Annotation Format", padding=6)
        annot_frame.pack(fill="x", **pad)
        self._annot_var = tk.StringVar(value=self.config.annotation_format.value)
        annot_row = ttk.Frame(annot_frame)
        annot_row.pack(fill="x")
        ttk.Radiobutton(
            annot_row, text="Stars (***)", variable=self._annot_var,
            value=AnnotationFormat.STARS.value, command=self._sync_annotation,
        ).pack(side="left", padx=8)
        ttk.Radiobutton(
            annot_row, text="Scientific (p=1.2e-4)", variable=self._annot_var,
            value=AnnotationFormat.SCIENTIFIC.value, command=self._sync_annotation,
        ).pack(side="left", padx=8)
        ttk.Radiobutton(
            annot_row, text="Letters (a, b, ab)", variable=self._annot_var,
            value=AnnotationFormat.LETTERS.value, command=self._sync_annotation,
        ).pack(side="left", padx=8)
        self._ns_var = tk.BooleanVar(value=self.config.show_ns)
        self._ns_check = ttk.Checkbutton(
            annot_frame, text='Show "ns" labels', variable=self._ns_var
        )
        self._ns_check.pack(anchor="w", padx=8, pady=(4, 0))

        # -- Statistics: test, post-hoc, comparisons, pairing --
        comp_frame = ttk.Labelframe(stats_frame, text="Statistics", padding=6)
        comp_frame.pack(fill="x", **pad)
        stats_grid = ttk.Frame(comp_frame)
        stats_grid.pack(fill="x", padx=8, pady=(0, 4))
        stats_grid.columnconfigure(1, weight=1)
        for row, text in enumerate(("Data type", "Test", "Post-hoc", "Compare")):
            ttk.Label(stats_grid, text=text).grid(row=row, column=0, sticky="w", pady=2)

        self._data_type_var = tk.StringVar(value=DATA_TYPE_LABELS[self.config.data_type])
        self._data_type_combo = ttk.Combobox(
            stats_grid, textvariable=self._data_type_var, state="readonly", width=30,
            values=list(DATA_TYPE_LABELS.values()),
        )
        self._data_type_combo.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=2)
        self._data_type_combo.bind(
            "<<ComboboxSelected>>", lambda _event: self._sync_test_choices(), add="+",
        )
        self._paired_var = tk.BooleanVar(value=self.config.paired)
        self._method_labels = self._current_method_labels()
        self._method_var = tk.StringVar(
            value=self._label_for(self.config.stats_method)
        )
        self._method_combo = ttk.Combobox(
            stats_grid, textvariable=self._method_var, state="readonly", width=30,
        )
        self._method_combo.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=2)
        self._method_combo.bind(
            "<<ComboboxSelected>>", lambda _event: self._sync_posthoc(), add="+",
        )
        # The post-hoc test follows the recommended one until the user picks.
        self._posthoc_picked = self.config.posthoc is not PostHoc.AUTO
        self._posthoc_var = tk.StringVar(
            value=POSTHOC_LABELS.get(self.config.posthoc, "")
        )
        self._posthoc_combo = ttk.Combobox(
            stats_grid, textvariable=self._posthoc_var, state="readonly", width=30,
        )
        self._posthoc_combo.grid(row=2, column=1, sticky="ew", padx=(8, 0), pady=2)
        self._posthoc_combo.bind(
            "<<ComboboxSelected>>", lambda _event: self._on_posthoc_picked(), add="+",
        )

        control_val = self.config.control_group if self.config.control_group else "all_pairwise"
        self._control_var = tk.StringVar(value=control_val)
        choices = ["All pairwise"] + list(self.group_names)
        self._control_combo = ttk.Combobox(
            stats_grid, textvariable=self._control_var,
            values=choices, state="readonly", width=30,
        )
        self._control_combo.grid(row=3, column=1, sticky="ew", padx=(8, 0), pady=2)
        self._paired_check = ttk.Checkbutton(
            stats_grid, text="Paired", variable=self._paired_var,
            command=self._on_paired_toggle,
        )
        self._paired_check.grid(row=4, column=0, columnspan=2, sticky="w", pady=2)
        # One line, shown only while Auto runs the rank tests on detected scores
        self._ordinal_hint = ttk.Label(stats_grid, text="", foreground="gray", wraplength=360)
        self._ordinal_hint.grid(row=5, column=0, columnspan=2, sticky="w", pady=(2, 0))
        self._ordinal_hint.grid_remove()
        # Same pattern as the ordinal hint: suggest Nested, never switch the test.
        self._nested_hint = ttk.Label(stats_grid, text="", foreground="gray", wraplength=360)
        self._nested_hint.grid(row=6, column=0, columnspan=2, sticky="w", pady=(2, 0))
        self._nested_hint.grid_remove()
        self._nested_var = tk.BooleanVar(
            value=self.config.preset_superplot_test.value == "nested"
        )
        self._nested_chosen = bool(self._nested_var.get())
        self._nested_check = ttk.Checkbutton(
            stats_grid, text="Nested model", variable=self._nested_var,
            command=self._on_nested_toggle,
        )
        self._nested_check.grid(row=7, column=0, columnspan=2, sticky="w", pady=2)
        self._nested_check.grid_remove()
        if len(self.group_names) < 2:
            self._paired_check.grid_remove()
        # Follows the preset's or a recognised control until the user picks.
        self._comparison_auto = True
        if self.config.control_group and self.config.control_group in self.group_names:
            self._control_combo.set(self.config.control_group)
        else:
            self._control_combo.set(find_control_group(self.group_names) or "All pairwise")
        bracket_row = ttk.Frame(comp_frame)
        bracket_row.pack(fill="x", padx=8, pady=(0, 4))
        self._bracket_button = ttk.Button(
            bracket_row, text="Choose brackets…", command=self._open_bracket_picker,
        )
        self._bracket_button.pack(side="left")
        self._bracket_summary = tk.StringVar()
        ttk.Label(bracket_row, textvariable=self._bracket_summary).pack(side="left", padx=8)
        self._control_combo.bind(
            "<<ComboboxSelected>>", lambda _event: self._on_comparison_picked(), add="+",
        )
        self._update_bracket_summary()
        self._sync_test_choices()
        self._sync_annotation()
        self._sync_grouped()

        # -- Title --
        title_frame = ttk.Labelframe(general_frame, text="Chart Title (optional)", padding=6)
        title_frame.pack(fill="x", **pad)
        self._title_var = tk.StringVar(value=self.config.title)
        ttk.Entry(title_frame, textvariable=self._title_var, width=30).pack(
            fill="x", padx=8, pady=4
        )

        # -- Y-axis label --
        label_frame = ttk.Labelframe(general_frame, text="Y-axis Label", padding=6)
        label_frame.pack(fill="x", **pad)
        self._ylabel_var = tk.StringVar(value=self.config.y_label)
        ttk.Entry(label_frame, textvariable=self._ylabel_var, width=30).pack(
            fill="x", padx=8, pady=4
        )

        # ===================== Theme tab =====================
        theme_tab, theme_content = self._make_scrollable(notebook)

        self._theme = ThemeControls(
            ttk, theme_content, self.config, pad, points_parent=chart_frame,
        )

        # -- Reset Settings --
        reset_frame = ttk.Labelframe(theme_content, text="Reset", padding=6)
        reset_frame.pack(fill="x", **pad)
        if HAS_TTKB:
            ttkb.Button(
                reset_frame, text="Reset All Settings to Defaults",
                command=self._on_reset, bootstyle="warning-outline",
            ).pack(anchor="w", padx=8, pady=4)
        else:
            ttk.Button(
                reset_frame, text="Reset All Settings to Defaults",
                command=self._on_reset,
            ).pack(anchor="w", padx=8, pady=4)

        # ===================== Preset tab =====================
        preset_tab, preset_content = self._make_scrollable(notebook)

        # --- Experiment Preset ---
        exp_frame = ttk.Labelframe(preset_content, text="Experiment Preset", padding=6)
        exp_frame.pack(fill="x", **pad)

        self._exp_var = tk.StringVar(value=self.config.experiment_preset.value)
        exp_labels = PRESET_LABELS
        exp_combo = ttk.Combobox(
            exp_frame,
            textvariable=self._exp_var,
            values=[f"{exp_labels[ep]}" for ep in ExperimentPreset],
            state="readonly", width=28,
        )
        exp_combo.pack(fill="x", padx=8, pady=4)
        self._exp_value_map = {exp_labels[ep]: ep.value for ep in ExperimentPreset}
        self._exp_label_map = {ep.value: exp_labels[ep] for ep in ExperimentPreset}
        self._exp_var.set(self._exp_label_map.get(self.config.experiment_preset.value, "None"))

        # -- WB sub-frame --
        self._wb_frame = ttk.Frame(exp_frame)
        ttk.Label(self._wb_frame, text="Control group:").pack(anchor="w", padx=8)
        self._wb_control_var = tk.StringVar(value=self.config.preset_control_group or (self.group_names[0] if self.group_names else ""))
        self._wb_control_combo = ttk.Combobox(
            self._wb_frame, textvariable=self._wb_control_var,
            values=self.group_names, state="readonly", width=24,
        )
        self._wb_control_combo.pack(fill="x", padx=8, pady=2)
        self._wb_ref_var = tk.BooleanVar(value=self.config.preset_has_reference)
        self._wb_ref_check = ttk.Checkbutton(
            self._wb_frame, text="Has reference protein (e.g. GAPDH)",
            variable=self._wb_ref_var, command=self._sync_reference_rows,
        )
        self._wb_ref_check.pack(anchor="w", padx=8)
        self._wb_reference_row, self._wb_reference_var, self._wb_reference_combo = (
            self._reference_row(ttk, self._wb_frame, self.config.preset_reference_protein)
        )
        # What the rows are (from 1.8). For WB this replaces Paired.
        self._wb_matched_var = tk.BooleanVar(value=self.config.preset_wb_matched)
        ttk.Label(self._wb_frame, text="Replicates are:").pack(anchor="w", padx=8, pady=(6, 0))
        self._wb_design_radios = []
        for text, matched in (("Independent samples", False), ("One experiment per row", True)):
            radio = ttk.Radiobutton(
                self._wb_frame, text=text, value=matched,
                variable=self._wb_matched_var, command=self._on_wb_matched_toggle,
            )
            radio.pack(anchor="w", padx=(16, 8), pady=(2, 0))
            self._wb_design_radios.append(radio)
        self._wb_normalize_frame = ttk.Frame(self._wb_frame)
        ttk.Label(self._wb_normalize_frame, text="Divide each row by:").pack(anchor="w", padx=(32, 8))
        self._wb_normalize_var = tk.StringVar(value=self.config.preset_wb_normalize.value)
        ttk.Radiobutton(
            self._wb_normalize_frame, text="Its own control (control = 1)",
            variable=self._wb_normalize_var, value=WBNormalize.EACH_ROW.value,
        ).pack(anchor="w", padx=(40, 16))
        ttk.Radiobutton(
            self._wb_normalize_frame,
            text="The mean of the controls",
            variable=self._wb_normalize_var, value=WBNormalize.CONTROL_MEAN.value,
        ).pack(anchor="w", padx=(40, 16))

        # -- qPCR sub-frame --
        self._qpcr_frame = ttk.Frame(exp_frame)
        ttk.Label(self._qpcr_frame, text="Control group:").pack(anchor="w", padx=8)
        self._qpcr_control_var = tk.StringVar(value=self.config.preset_control_group or (self.group_names[0] if self.group_names else ""))
        self._qpcr_control_combo = ttk.Combobox(
            self._qpcr_frame, textvariable=self._qpcr_control_var,
            values=self.group_names, state="readonly", width=24,
        )
        self._qpcr_control_combo.pack(fill="x", padx=8, pady=2)
        self._qpcr_ref_var = tk.BooleanVar(value=self.config.preset_has_reference)
        self._qpcr_ref_check = ttk.Checkbutton(
            self._qpcr_frame, text="Has reference gene (e.g. GAPDH)",
            variable=self._qpcr_ref_var,
            command=self._on_qpcr_ref_toggle,
        )
        self._qpcr_ref_check.pack(anchor="w", padx=8)
        self._qpcr_reference_row, self._qpcr_reference_var, self._qpcr_reference_combo = (
            self._reference_row(ttk, self._qpcr_frame, self.config.preset_reference_gene)
        )
        self._qpcr_format_frame = ttk.Frame(self._qpcr_frame)
        self._qpcr_format_var = tk.StringVar(value=self.config.preset_input_format)
        ttk.Radiobutton(
            self._qpcr_format_frame, text="\u0394Ct (pre-computed)",
            variable=self._qpcr_format_var, value="delta_ct",
        ).pack(anchor="w", padx=8)
        ttk.Radiobutton(
            self._qpcr_format_frame, text="Raw Ct (target + reference rows)",
            variable=self._qpcr_format_var, value="raw_ct",
        ).pack(anchor="w", padx=8)
        self._on_qpcr_ref_toggle()

        # -- CCK-8 sub-frame --
        self._cck8_frame = ttk.Frame(exp_frame)
        ttk.Label(self._cck8_frame, text="Control group:").pack(anchor="w", padx=8)
        cck8_ctrl_default = self.config.preset_control_group or self._guess_control()
        self._cck8_control_var = tk.StringVar(value=cck8_ctrl_default)
        self._cck8_control_combo = ttk.Combobox(
            self._cck8_frame, textvariable=self._cck8_control_var,
            values=self.group_names, state="readonly", width=24,
        )
        self._cck8_control_combo.pack(fill="x", padx=8, pady=2)
        ttk.Label(self._cck8_frame, text="Blank group:").pack(anchor="w", padx=8)
        blank_choices = ["(none)"] + list(self.group_names)
        cck8_blank_default = self.config.preset_blank_group or self._guess_blank()
        self._cck8_blank_var = tk.StringVar(
            value=cck8_blank_default or "(none)"
        )
        self._cck8_blank_combo = ttk.Combobox(
            self._cck8_frame, textvariable=self._cck8_blank_var,
            values=blank_choices, state="readonly", width=24,
        )
        self._cck8_blank_combo.pack(fill="x", padx=8, pady=2)
        # Readout
        readout_row = ttk.Frame(self._cck8_frame)
        readout_row.pack(fill="x", padx=8, pady=(4, 2))
        ttk.Label(readout_row, text="Readout:").pack(side="left")
        self._cck8_readout_var = tk.StringVar(
            value=_readout_label(self.config.preset_readout)
        )
        ttk.Combobox(
            readout_row, textvariable=self._cck8_readout_var,
            values=list(READOUT_LABELS), state="readonly", width=14,
        ).pack(side="left", padx=(8, 0))
        # Figure
        ttk.Label(self._cck8_frame, text="Figures:").pack(anchor="w", padx=8, pady=(4, 0))
        figure = self.config.preset_dose_figure
        self._cck8_groups_var = tk.BooleanVar(value=figure.shows_groups)
        self._cck8_curve_var = tk.BooleanVar(value=figure.shows_curve)
        ttk.Checkbutton(
            self._cck8_frame, text="Compare groups",
            variable=self._cck8_groups_var, command=self._sync_cck8,
        ).pack(anchor="w", padx=16)
        self._cck8_curve_check = ttk.Checkbutton(
            self._cck8_frame, text="Dose-response curve",
            variable=self._cck8_curve_var, command=self._sync_cck8,
        )
        self._cck8_curve_check.pack(anchor="w", padx=16)
        # IC50, available with any figure
        self._cck8_ic50_var = tk.BooleanVar(value=self.config.preset_fit_ic50)
        self._cck8_ic50_check = ttk.Checkbutton(
            self._cck8_frame, text="Calculate IC50",
            variable=self._cck8_ic50_var, command=self._sync_cck8,
        )
        self._cck8_ic50_check.pack(anchor="w", padx=8, pady=(4, 0))
        # Concentrations come from the headers and are shown for checking only.
        self._cck8_dose_label = ttk.Label(
            self._cck8_frame, text="", foreground="gray", wraplength=360,
        )
        self._cck8_dose_label.pack(anchor="w", padx=8, pady=2)
        # X-axis scale selector (curve only)
        self._cck8_axis_frame = ttk.Frame(self._cck8_frame)
        axis_row = ttk.Frame(self._cck8_axis_frame)
        axis_row.pack(fill="x", padx=8, pady=(4, 2))
        ttk.Label(axis_row, text="X-axis scale:").pack(side="left")
        self._cck8_axis_labels = {
            "Auto": "auto", "Log": "log", "Linear": "linear",
        }
        self._cck8_axis_label_rev = {v: k for k, v in self._cck8_axis_labels.items()}
        self._cck8_axis_scale_var = tk.StringVar(
            value=self._cck8_axis_label_rev.get(
                self.config.preset_dose_axis_scale.value, "Auto"
            )
        )
        ttk.Combobox(
            axis_row,
            textvariable=self._cck8_axis_scale_var,
            values=["Auto", "Log", "Linear"],
            state="readonly",
            width=10,
        ).pack(side="left", padx=(8, 0))
        # Box plot (curve only, and only with enough wells)
        self._cck8_box_var = tk.BooleanVar(value=self.config.preset_dose_box)
        self._cck8_box_check = ttk.Checkbutton(
            self._cck8_axis_frame, text="Box plot at each dose",
            variable=self._cck8_box_var,
        )
        self._cck8_box_check.pack(anchor="w", padx=8, pady=(4, 0))
        # Fit method selector (curve or IC50)
        self._cck8_fit_frame = ttk.Frame(self._cck8_frame)
        fit_row = ttk.Frame(self._cck8_fit_frame)
        fit_row.pack(fill="x", padx=8, pady=(4, 2))
        ttk.Label(fit_row, text="Fit method:").pack(side="left")
        self._cck8_fit_labels = {
            "Auto": "auto", "3PL (top=100)": "three_pl", "Log-linear": "log_linear",
        }
        self._cck8_fit_label_rev = {v: k for k, v in self._cck8_fit_labels.items()}
        self._cck8_fit_method_var = tk.StringVar(
            value=self._cck8_fit_label_rev.get(
                self.config.preset_fit_method.value, "Auto"
            )
        )
        ttk.Combobox(
            fit_row,
            textvariable=self._cck8_fit_method_var,
            values=["Auto", "3PL (top=100)", "Log-linear"],
            state="readonly",
            width=14,
        ).pack(side="left", padx=(8, 0))
        # Bound to the widgets, not the variables: reselecting data updates the
        # variables one by one, and a sync in between would see a stale pair.
        for combo in (self._cck8_control_combo, self._cck8_blank_combo):
            combo.bind("<<ComboboxSelected>>", lambda _: self._sync_cck8())
        for combo in (
            self._wb_control_combo, self._qpcr_control_combo, self._cck8_control_combo,
        ):
            combo.bind("<<ComboboxSelected>>", lambda _: self._sync_comparison(), add="+")

        # -- ELISA sub-frame --
        self._elisa_frame = ttk.Frame(exp_frame)
        ttk.Label(
            self._elisa_frame,
            text="Use the ELISA button.",
            foreground="gray",
        ).pack(anchor="w", padx=8)

        # -- LDH, dual luciferase, migration / invasion / colony (1.8) --
        self._simple = SimplePresetControls(
            ttk, exp_frame, self.config, self.group_names,
            self._guess_control, self._guess_blank,
        )
        for combo in self._simple.control_combos():
            combo.bind("<<ComboboxSelected>>", lambda _: self._sync_comparison(), add="+")

        # -- IF / IHC SuperPlot --
        self._superplot_frame = ttk.Frame(exp_frame)
        ttk.Label(self._superplot_frame, text="Table:").pack(anchor="w", padx=8)
        layout = self.table_layout or (
            "long" if self._raw_looks_long() else "wide"
        )
        self._superplot_layout_var = tk.StringVar(value=layout)
        layout_row = ttk.Frame(self._superplot_frame)
        layout_row.pack(fill="x", padx=8, pady=2)
        ttk.Radiobutton(
            layout_row, text="Wide table", variable=self._superplot_layout_var,
            value="wide", command=self._on_superplot_layout,
        ).pack(side="left")
        ttk.Radiobutton(
            layout_row, text="Long table", variable=self._superplot_layout_var,
            value="long", command=self._on_superplot_layout,
        ).pack(side="left", padx=(12, 0))
        self._superplot_columns = ttk.Frame(self._superplot_frame)
        self._superplot_column_vars: dict[str, tk.StringVar] = {}
        self._superplot_column_combos: dict[str, Any] = {}
        none = "(none)"
        names = self.column_names
        defaults = {
            "group": self.config.preset_group_column,
            "bio": self.config.preset_bio_column,
            "tech": self.config.preset_tech_column,
            "value": self.config.preset_value_column,
        }
        guessed = self._guess_superplot_columns()
        for role, label, optional in (
            ("group", "Group:", False),
            ("bio", "Bio:", False),
            ("tech", "Tech:", True),
            ("value", "Value:", False),
        ):
            ttk.Label(self._superplot_columns, text=label).pack(anchor="w", padx=8)
            initial = defaults[role] if defaults[role] in names else guessed.get(role, "")
            if optional and not initial:
                initial = none
            var = tk.StringVar(value=initial or none)
            box = ttk.Combobox(
                self._superplot_columns, textvariable=var, state="readonly", width=24,
                values=([none] if optional else []) + names,
            )
            box.pack(fill="x", padx=8, pady=2)
            box.bind("<<ComboboxSelected>>", lambda _event: self._refresh_superplot_from_raw())
            self._superplot_column_vars[role] = var
            self._superplot_column_combos[role] = box
        ttk.Label(self._superplot_frame, text="Technical values:").pack(anchor="w", padx=8, pady=(6, 0))
        self._superplot_agg_var = tk.StringVar(
            value=self.config.preset_tech_aggregate.value
        )
        agg_row = ttk.Frame(self._superplot_frame)
        agg_row.pack(fill="x", padx=8, pady=2)
        ttk.Radiobutton(
            agg_row, text="Mean", variable=self._superplot_agg_var,
            value=TechAggregate.MEAN.value,
        ).pack(side="left")
        ttk.Radiobutton(
            agg_row, text="Median", variable=self._superplot_agg_var,
            value=TechAggregate.MEDIAN.value,
        ).pack(side="left", padx=(12, 0))
        self._superplot_bars_var = tk.BooleanVar(value=self.config.preset_superplot_bars)
        ttk.Checkbutton(
            self._superplot_frame, text="Group-mean bars",
            variable=self._superplot_bars_var,
        ).pack(anchor="w", padx=8, pady=2)
        self._sync_superplot_layout()

        # Wire up preset switching
        self._exp_var.trace_add("write", lambda *_: self._on_preset_change())
        self._on_preset_change()

        # --- Output Options ---
        output_frame = ttk.Labelframe(preset_content, text="Output Options", padding=6)
        output_frame.pack(fill="x", **pad)

        self._output_stats_var = tk.BooleanVar(value=self.config.output_stats)
        ttk.Checkbutton(
            output_frame, text="Write stats table to Excel",
            variable=self._output_stats_var,
        ).pack(anchor="w", padx=8)

        self._output_data_var = tk.BooleanVar(value=self.config.output_data)
        ttk.Checkbutton(
            output_frame, text="Write processed data to Excel",
            variable=self._output_data_var,
        ).pack(anchor="w", padx=8)

        # ===================== Export tab =====================
        export_tab, export_content = self._make_scrollable(notebook)

        export_frame = ttk.Labelframe(export_content, text="Export Settings", padding=6)
        export_frame.pack(fill="x", **pad)

        self._export_var = tk.BooleanVar(value=bool(self.config.export_path))
        self._export_check = ttk.Checkbutton(
            export_frame, text="Export to file",
            variable=self._export_var, command=self._toggle_export,
        )
        self._export_check.pack(anchor="w", padx=8)

        # Format
        fmt_row = ttk.Frame(export_frame)
        fmt_row.pack(fill="x", padx=8, pady=4)
        ttk.Label(fmt_row, text="Format:").pack(side="left")
        self._export_fmt_labels = {
            "PNG image": "png",
            "TIFF image": "tiff",
            "JPEG image": "jpg",
            "SVG image": "svg",
            "PDF document": "pdf",
        }
        _fmt_rev = {v: k for k, v in self._export_fmt_labels.items()}
        _cur_fmt = _fmt_rev.get(self.config.export_format, "PNG image")
        self._export_fmt_var = tk.StringVar(value=_cur_fmt)
        self._export_fmt_combo = ttk.Combobox(
            fmt_row, textvariable=self._export_fmt_var,
            values=list(self._export_fmt_labels.keys()),
            state="readonly", width=16,
        )
        self._export_fmt_combo.pack(side="left", padx=(8, 0))
        self._export_fmt_combo.bind("<<ComboboxSelected>>", lambda _: self._update_export_ext())

        # DPI
        dpi_row = ttk.Frame(export_frame)
        dpi_row.pack(fill="x", padx=8, pady=4)
        ttk.Label(dpi_row, text="DPI:").pack(side="left")
        self._export_dpi_var = tk.StringVar(value=str(self.config.export_dpi))
        self._export_dpi_combo = ttk.Combobox(
            dpi_row, textvariable=self._export_dpi_var,
            values=["150", "300", "600", "1200"],
            state="readonly", width=16,
        )
        self._export_dpi_combo.pack(side="left", padx=(8, 0))

        # Path
        path_row = ttk.Frame(export_frame)
        path_row.pack(fill="x", padx=8, pady=4)
        ttk.Label(path_row, text="Path:").pack(side="left")
        self._export_path_var = tk.StringVar(value=self.config.export_path)
        self._export_entry = ttk.Entry(
            path_row, textvariable=self._export_path_var, width=24,
        )
        self._export_entry.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self._browse_btn = ttk.Button(
            path_row, text="Browse...", command=self._browse_export,
        )
        self._browse_btn.pack(side="left", padx=(4, 0))
        self._toggle_export()
        if self.hide_file_export:
            self._export_var.set(False)
            self._toggle_export()
            self._export_check.configure(state="disabled")

        updates_frame = ttk.Labelframe(export_content, text="Updates", padding=6)
        updates_frame.pack(fill="x", **pad)
        self._update_var = tk.BooleanVar(value=self.config.check_updates)
        ttk.Checkbutton(
            updates_frame, text="Tell me about new versions (checks once a day)",
            variable=self._update_var,
        ).pack(anchor="w", padx=8, pady=2)

        # Preset first: this dialog is for a quick figure. Statistics, then
        # Figure and Theme decide the tests, chart content and appearance.
        # Export stays last.
        notebook.add(preset_tab, text="  Preset  ")
        notebook.add(stats_tab, text="  Statistics  ")
        notebook.add(general_tab, text="  Figure  ")
        notebook.add(theme_tab, text="  Theme  ")
        notebook.add(export_tab, text="  Export  ")
        notebook.select(preset_tab)
        self._notebook = notebook
        self._data_tabs = (preset_tab, stats_tab, general_tab, theme_tab, export_tab)

        # One gray line when a newer release is out (never installs anything)
        self._update_notice = ttk.Label(root, text="", foreground="gray", cursor="hand2")
        self._update_url = ""
        self._update_notice.bind("<Button-1>", lambda _event: self._open_update_page())
        if self.config.check_updates:
            self._show_update_notice(start_background_check())

        # --- OK / Cancel buttons ---
        btn_frame = ttk.Frame(root)
        btn_frame.pack(fill="x", padx=10, pady=(5, 10))
        if HAS_TTKB:
            self._ok_button = ttkb.Button(
                btn_frame, text="OK", command=self._on_ok,
                bootstyle="success", width=10,
            )
            self._ok_button.pack(side="right", padx=4)
            ttkb.Button(
                btn_frame, text="Cancel", command=self._on_cancel,
                bootstyle="secondary", width=10,
            ).pack(side="right", padx=4)
        else:
            self._ok_button = ttk.Button(btn_frame, text="OK", command=self._on_ok)
            self._ok_button.pack(side="right", padx=4)
            ttk.Button(btn_frame, text="Cancel", command=self._on_cancel).pack(
                side="right", padx=4
            )

        self._set_data_enabled()

    def _show_update_notice(self, running: Any = None, tries: int = 0) -> None:
        """Show the cached notice; while a check runs, look again for up to 5 s."""
        found = update_notice()
        if found is not None:
            text, self._update_url = found
            self._update_notice.configure(text=text)
            if not self._update_notice.winfo_ismapped():
                self._update_notice.pack(fill="x", padx=12, pady=(2, 0))
            return
        if running is not None and running.is_alive() and tries < 10:
            with suppress(Exception):
                self._root.after(500, lambda: self._show_update_notice(running, tries + 1))

    def _open_update_page(self) -> None:
        if self._update_url:
            import webbrowser

            with suppress(Exception):
                webbrowser.open(self._update_url)

    def _set_data_enabled(self) -> None:
        selected = self._notebook.select()
        if selected and selected in {str(tab) for tab in self._data_tabs}:
            self._data_selected_tab = selected
        state = "normal" if self.group_names else "disabled"
        for tab in self._data_tabs:
            self._notebook.tab(tab, state=state)
        # Restore only data-dependent controls, preserving preset/export limits.
        for control, enabled_state in self._data_control_states.items():
            control.configure(state=enabled_state if self.group_names else "disabled")
        self._ok_button.configure(state=state)
        if self.group_names:
            # Disabling every tab clears selection; macOS ttk also needs the
            # visible tab reselected after unlocking to redraw its contents.
            self._notebook.select(self._data_selected_tab or str(self._data_tabs[0]))
        self._notebook.update_idletasks()

    def _on_select_data(self) -> None:
        if self.request_selection is None:
            return
        self._selection_button.configure(state="disabled")
        self._ok_button.configure(state="disabled")
        try:
            summary = self.request_selection()
            if summary is not None:
                self._apply_data(summary)
            else:
                self._summary_label.configure(text=selection_banner(
                    self.group_names, self.group_sizes, self.selection_label
                ) + " (selection cancelled or timed out; you can retry)")
        except Exception as exc:
            if not self._closed:
                messagebox.showerror("Invalid Range", str(exc), parent=self._root)
        finally:
            if not self._closed:
                self._selection_button.configure(state="normal")
                self._set_data_enabled()

    def _show_groups(self, view: SelectionSummary) -> None:
        """List the groups and row labels of *view* wherever they are chosen."""
        self.group_names = view.group_names
        self.group_sizes = view.group_sizes
        self.looks_ordinal = view.looks_ordinal
        self.row_labels = list(dict.fromkeys(view.row_labels))
        for var, combo in (
            (self._wb_reference_var, self._wb_reference_combo),
            (self._qpcr_reference_var, self._qpcr_reference_combo),
        ):
            combo.configure(values=self.row_labels)
            if var.get() not in self.row_labels:
                var.set(find_reference(self.row_labels) if self.row_labels else "")
        self._summary_label.configure(text=selection_banner(
            self.group_names, self.group_sizes, self.selection_label
        ))
        for name in ("wb", "qpcr", "cck8"):
            getattr(self, f"_{name}_control_combo").configure(values=self.group_names)
            control_var = getattr(self, f"_{name}_control_var")
            if control_var.get() not in self.group_names:
                control_var.set(self._guess_control())
        blank_choices = ["(none)"] + self.group_names
        self._cck8_blank_combo.configure(values=blank_choices)
        if self._cck8_blank_var.get() not in blank_choices:
            self._cck8_blank_var.set(self._guess_blank() or "(none)")
        if hasattr(self, "_simple"):
            self._simple.set_groups(self.group_names)
        comparison_choices = ["All pairwise"] + self.group_names
        current_control = self._control_combo.get()
        self._control_combo.configure(values=comparison_choices)
        if current_control not in comparison_choices:
            self._comparison_auto = True
        self._sync_comparison()

    def _on_grouped_toggle(self) -> None:
        """Tick or untick the grouped chart.

        A first column of numbers is data until the chart is grouped; then it
        names the clusters and leaves the groups.
        """
        clusters = self._numeric_clusters
        if clusters is None:
            self._sync_grouped()
            return
        if self._grouped_var.get() and self._plain_groups is None:
            self._plain_groups = SelectionSummary(
                self.group_names, self.group_sizes, self.selection_label or "", False,
                self.selected_payload, looks_ordinal=self.looks_ordinal,
            )
            self._show_groups(clusters)
        elif not self._grouped_var.get() and self._plain_groups is not None:
            plain, self._plain_groups = self._plain_groups, None
            self._show_groups(plain)
        self._sync_paired_check()
        self._on_preset_change()
        self._sync_test_choices()

    def _on_paired_toggle(self) -> None:
        self._sync_test_choices()

    def _on_wb_matched_toggle(self) -> None:
        self._sync_wb_matched()
        self._sync_test_choices()

    def _sync_paired_check(self) -> None:
        if len(self.group_names) >= 2:
            self._paired_check.grid()
        else:
            self._paired_check.grid_remove()
            self._paired_var.set(False)
        self._sync_wb_matched()

    def _apply_data(self, summary: SelectionSummary) -> None:
        had_data = bool(self.group_names)
        self.selection_label = summary.label
        self.selected_payload = summary.payload
        self._numeric_clusters = summary.numeric_clusters
        self._plain_groups = None
        if summary.raw_rows is not None:
            self.raw_rows = [list(row) for row in summary.raw_rows]
        if summary.column_names:
            self.column_names = list(summary.column_names)
        if summary.table_layout:
            self.table_layout = summary.table_layout
        self.nested_suggested = bool(summary.nested_suggested)
        self._show_groups(summary)
        if not had_data and summary.has_label_column:
            self._wb_ref_var.set(True)
            self._qpcr_ref_var.set(True)
        if summary.has_label_column and self._exp_var.get() == "None":
            self._exp_var.set(self._exp_label_map["wb"])
        self._on_qpcr_ref_toggle()
        self._sync_paired_check()
        self._on_preset_change()
        self._sync_test_choices()
        self._sync_grouped()
        self._set_data_enabled()

    def _make_scrollable(self, parent):
        """Create a scrollable frame inside parent.

        Returns (tab_widget, content_frame) where tab_widget is added to the
        Notebook and content_frame is where child widgets should be packed.
        """
        if HAS_TTKB:
            wrapper = ttkb.Frame(parent)
            sf = ScrolledFrame(wrapper, autohide=True, padding=5)
            sf.pack(fill="both", expand=True)
            return wrapper, sf
        else:
            from tkinter import ttk
            f = ttk.Frame(parent, padding=5)
            return f, f

    # ------------------------------------------------------------------
    # Helpers (unchanged logic)
    # ------------------------------------------------------------------

    def _comparison_pairs(self) -> list[tuple[str, str]]:
        """Comparisons the current mode will test, in display order."""
        names = self._series_names()
        control = self._control_combo.get()
        if control in names:
            return [(control, name) for name in names if name != control]
        return [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]

    def _update_bracket_summary(self) -> None:
        if not hasattr(self, "_bracket_summary"):
            return  # widgets not built yet
        if self._letters():
            self._bracket_summary.set("Letters replace brackets")
            return
        pairs = self._comparison_pairs()
        hidden = sum(frozenset(pair) in self._hidden_pairs for pair in pairs)
        self._bracket_summary.set(
            "All brackets shown" if not hidden else f"{hidden} of {len(pairs)} hidden"
        )

    def _open_bracket_picker(self) -> tuple[Any, dict[tuple[str, str], Any]] | None:
        """Checklist of comparisons; ticked ones get a bracket."""
        pairs = self._comparison_pairs()
        if not pairs:
            return None
        ttk = _ttk_module()
        window = tk.Toplevel(self._root)
        window.title("Choose brackets")
        window.transient(self._root)
        box = ttk.Frame(window)
        box.pack(fill="both", expand=True, padx=10, pady=(10, 0))
        choices: dict[tuple[str, str], Any] = {}
        rows = 12
        for index, pair in enumerate(pairs):
            var = tk.BooleanVar(value=frozenset(pair) not in self._hidden_pairs)
            ttk.Checkbutton(box, text=f"{pair[0]}  vs  {pair[1]}", variable=var).grid(
                row=index % rows, column=index // rows, sticky="w", padx=6, pady=1,
            )
            choices[pair] = var

        def set_all(value: bool) -> None:
            for var in choices.values():
                var.set(value)

        def apply() -> None:
            self._apply_bracket_picker(choices)
            window.destroy()

        buttons = ttk.Frame(window)
        buttons.pack(fill="x", padx=10, pady=10)
        ttk.Button(buttons, text="Show all", command=lambda: set_all(True)).pack(side="left")
        ttk.Button(buttons, text="Hide all", command=lambda: set_all(False)).pack(
            side="left", padx=6,
        )
        ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="right")
        ttk.Button(buttons, text="OK", command=apply).pack(side="right", padx=6)
        return window, choices

    def _apply_bracket_picker(self, choices: dict[tuple[str, str], Any]) -> None:
        for pair, var in choices.items():
            if var.get():
                self._hidden_pairs.discard(frozenset(pair))
            else:
                self._hidden_pairs.add(frozenset(pair))
        self._update_bracket_summary()

    def _guess_control(self) -> str:
        """Control for a preset, which always needs one."""
        for g in self.group_names:
            if is_control_name(g):
                return g
        if len(self.group_names) >= 2 and self.group_names[0].lower() in (
            "blank", "blk", "bg", "background",
        ):
            return self.group_names[1]
        return self.group_names[0] if self.group_names else ""

    def _guess_blank(self) -> str:
        for g in self.group_names:
            if g.lower() in ("blank", "blk", "bg", "background"):
                return g
        return ""

    def _preset_value(self) -> str:
        exp_var = getattr(self, "_exp_var", None)
        if exp_var is None:
            return "none"
        return getattr(self, "_exp_value_map", {}).get(exp_var.get(), "none")

    def _wb_matched(self) -> bool:
        """Whether this is a Western blot with one experiment per row."""
        variable = getattr(self, "_wb_matched_var", None)  # None: widgets not built yet
        return variable is not None and bool(variable.get()) and self._preset_value() == "wb"

    def _paired(self) -> bool:
        """Paired as it applies: a Western blot has "Replicates are" instead."""
        return bool(self._paired_var.get()) and self._preset_value() != "wb"

    def _sync_wb_matched(self) -> None:
        """For WB the rows are matched by "Replicates are", not by Paired; the
        "divide by" choice shows only with one experiment per row."""
        if not hasattr(self, "_wb_normalize_frame"):
            return
        two_way = self._grouped() and self._grouped_mode() is GroupedStats.TWO_WAY
        if two_way:  # for unpaired data only
            self._wb_matched_var.set(False)
        self._wb_design_radios[1].configure(state="disabled" if two_way else "normal")
        matched = self._wb_matched()
        if self._preset_value() == "wb":
            self._paired_check.grid_remove()
        elif len(self.group_names) >= 2:
            self._paired_check.grid()
        if matched:
            self._wb_normalize_frame.pack(fill="x", pady=(2, 0))
        else:
            self._wb_normalize_frame.pack_forget()

    def _on_preset_change(self) -> None:
        label = self._exp_var.get()
        val = self._exp_value_map.get(label, "none")
        simple = self._simple.frames()
        for frame in (self._wb_frame, self._qpcr_frame, self._cck8_frame, self._elisa_frame,
                      self._superplot_frame, *simple.values()):
            frame.pack_forget()
        if val == "wb":
            self._wb_frame.pack(fill="x", pady=4)
        elif val == "qpcr":
            self._qpcr_frame.pack(fill="x", pady=4)
        elif val == "cck8":
            self._cck8_frame.pack(fill="x", pady=4)
        elif val == "elisa":
            self._elisa_frame.pack(fill="x", pady=4)
        elif val == "superplot":
            self._superplot_frame.pack(fill="x", pady=4)
            self._refresh_superplot_from_raw()
        elif val in simple:
            simple[val].pack(fill="x", pady=4)
        self._sync_nested_controls(val == "superplot")
        self._sync_wb_matched()
        self._sync_test_choices()
        self._sync_error_space(val)
        self._sync_cck8()
        self._sync_comparison()
        self._sync_grouped()

    def _auto_comparison(self) -> str:
        """What new figures compare against: the preset's control, else a
        recognised control, else all pairs."""
        exp_var = getattr(self, "_exp_var", None)
        value_map = getattr(self, "_exp_value_map", {})
        preset = value_map.get(exp_var.get(), "none") if exp_var is not None else "none"
        variable = {
            "wb": getattr(self, "_wb_control_var", None),
            "qpcr": getattr(self, "_qpcr_control_var", None),
            "cck8": getattr(self, "_cck8_control_var", None),
        }.get(preset)
        if variable is None and hasattr(self, "_simple"):
            variable = self._simple.control_var(preset)
        names = self._series_names()
        if variable is not None and variable.get() in names:
            return str(variable.get())
        return find_control_group(names) or "All pairwise"

    def _sync_comparison(self) -> None:
        if getattr(self, "_comparison_auto", False) and not self._letters():
            self._control_combo.set(self._auto_comparison())
        self._update_bracket_summary()
        self._sync_posthoc()

    def _grouped(self) -> bool:
        variable = getattr(self, "_grouped_var", None)  # None: widgets not built yet
        return variable is not None and bool(variable.get()) and bool(self.row_labels)

    def _grouped_mode(self) -> GroupedStats:
        """What a grouped chart runs: Auto resolved for the chosen preset."""
        chosen = _GROUPED_STATS_BY_LABEL.get(self._grouped_stats_var.get(), GroupedStats.AUTO)
        if chosen is not GroupedStats.AUTO:
            return chosen
        if hasattr(self, "_exp_var"):
            preset = self._exp_value_map.get(self._exp_var.get(), "none")
        else:  # the preset widgets are built after the Figure tab
            preset = self.config.experiment_preset.value
        return GroupedStats.PER_CLUSTER if preset in ("wb", "qpcr") else GroupedStats.TWO_WAY

    def _series_names(self) -> list[str]:
        """The groups that are compared: the data columns, or with a swapped
        grouped chart the labels of the first column."""
        if self._grouped() and self._swap_var.get():
            return list(self.row_labels)
        return list(self.group_names)

    def _sync_grouped(self) -> None:
        """Enable what a grouped chart can use, and name what it compares."""
        if not hasattr(self, "_cluster_letters_check") or not hasattr(self, "_control_combo"):
            return  # widgets not built yet
        has_labels = bool(self.row_labels)
        if not has_labels:
            self._grouped_var.set(False)
        grouped = self._grouped()
        two_way = grouped and self._grouped_mode() is GroupedStats.TWO_WAY
        can_group = has_labels or self._numeric_clusters is not None
        self._grouped_check.configure(state="normal" if can_group else "disabled")
        self._grouped_stats_combo.configure(state="readonly" if grouped else "disabled")
        self._swap_check.configure(state="normal" if grouped else "disabled")
        self._cluster_letters_check.configure(state="normal" if two_way else "disabled")
        # A grouped chart has no line version.
        for radio in getattr(self, "_chart_radios", []):
            if str(radio.cget("value")) == ChartType.LINE.value:
                radio.configure(state="disabled" if grouped else "normal")
        if grouped and self._chart_var.get() == ChartType.LINE.value:
            self._chart_var.set(ChartType.BAR_SCATTER.value)
        # Two-way ANOVA is for unpaired data.
        if two_way:
            self._paired_var.set(False)
        self._paired_check.configure(state="disabled" if two_way else "normal")
        self._sync_wb_matched()
        choices = ["All pairwise", *self._series_names()]
        self._control_combo.configure(values=choices)
        if self._control_combo.get() not in choices:
            self._comparison_auto = True
        self._sync_comparison()
        self._sync_test_choices()

    def _letters(self) -> bool:
        variable = getattr(self, "_annot_var", None)  # None: widgets not built yet
        return variable is not None and variable.get() == AnnotationFormat.LETTERS.value

    def _sync_annotation(self) -> None:
        """Letters compare every pair and draw no brackets: lock those choices."""
        if not hasattr(self, "_bracket_button"):
            return  # widgets not built yet
        letters = self._letters()
        if letters:
            self._control_combo.set("All pairwise")
        elif str(self._control_combo.cget("state")) == "disabled":
            # Back from letters: follow the control again until the user picks.
            self._comparison_auto = True
            self._control_combo.set(self._auto_comparison())
        state = "disabled" if letters else "readonly"
        self._control_combo.configure(state=state)
        self._ns_check.configure(state="disabled" if letters else "normal")
        self._bracket_button.configure(state="disabled" if letters else "normal")
        self._update_bracket_summary()
        self._sync_posthoc()

    def _on_comparison_picked(self) -> None:
        self._comparison_auto = False
        self._update_bracket_summary()
        self._sync_posthoc()

    def _selected_data_type(self) -> DataType:
        return _DATA_TYPE_BY_LABEL.get(self._data_type_var.get(), DataType.AUTO)

    def _auto_ordinal(self) -> bool:
        """Whether Auto runs the rank tests on the selected data."""
        data_type = self._selected_data_type()
        return data_type is DataType.ORDINAL or (
            data_type is DataType.AUTO and self.looks_ordinal
        )

    def _current_method_labels(self) -> dict[StatsMethod, str]:
        if self._grouped() and self._grouped_mode() is GroupedStats.TWO_WAY:
            return {StatsMethod.AUTO: "Two-way ANOVA"}  # the only test of this design
        matched = self._wb_matched()
        return method_labels(
            matched or self._paired(), len(self.group_names),
            self._auto_ordinal(), log_ratios=matched,
        )

    def _label_for(self, method: StatsMethod) -> str:
        """The label of *method* among the current choices."""
        labels = self._method_labels
        if method not in labels:  # the one parametric choice of paired data
            method = (
                StatsMethod.WELCH if method is StatsMethod.EQUAL_VARIANCE
                else StatsMethod.AUTO
            )
        if method not in labels:  # a grouped chart's single test
            method = StatsMethod.AUTO
        return labels[method]

    def _selected_method(self) -> StatsMethod:
        chosen = self._method_var.get()
        for method, label in self._method_labels.items():
            if label == chosen:
                return method
        return StatsMethod.AUTO

    def _sync_test_choices(self) -> None:
        """Name the tests for the data, Paired and Data type, then the post-hoc tests."""
        if not hasattr(self, "_method_combo"):
            return  # widgets not built yet
        method = self._selected_method()
        self._method_labels = self._current_method_labels()
        self._method_combo.configure(values=list(self._method_labels.values()))
        self._method_var.set(self._label_for(method))
        self._sync_posthoc()

    def _posthoc_options(self) -> list[PostHoc]:
        names = self._series_names()
        if len(names) < 3:
            return []
        vs_control = self._control_combo.get() in names
        if self._grouped() and self._grouped_mode() is GroupedStats.TWO_WAY:
            # Comparisons on the model's pooled error
            return posthoc_choices(StatsMethod.EQUAL_VARIANCE, False, vs_control)
        return posthoc_choices(
            self._selected_method(),
            self._wb_matched() or self._paired(),
            vs_control,
            ordinal=self._auto_ordinal(),
        )

    def _on_nested_toggle(self) -> None:
        self._nested_chosen = bool(self._nested_var.get())
        self._sync_nested_hint()

    def nested_hint(self) -> str:
        """Why Nested is offered; empty unless the table is unbalanced and Nested is off."""
        exp_var = getattr(self, "_exp_var", None)
        value_map = getattr(self, "_exp_value_map", None)
        if exp_var is None or value_map is None:
            return ""
        if value_map.get(exp_var.get(), "none") != "superplot":
            return ""
        from .superplot import nested_hint as nested_hint_text
        return nested_hint_text(
            suggested=self.nested_suggested,
            nested_chosen=self._nested_chosen,
        )

    def _sync_nested_controls(self, superplot: bool) -> None:
        if not hasattr(self, "_nested_check"):
            return
        if superplot:
            self._nested_check.grid()
        else:
            self._nested_var.set(False)
            self._nested_chosen = False
            self._nested_check.grid_remove()
        self._sync_nested_hint()

    def _raw_looks_long(self) -> bool:
        if not self.raw_rows:
            return False
        from .superplot import looks_like_long_superplot
        return looks_like_long_superplot(self.raw_rows, self._superplot_column_config())

    def _guess_superplot_columns(self) -> dict[str, str]:
        names = self.column_names
        if not names and self.raw_rows:
            names = [str(cell).strip() if cell is not None else "" for cell in self.raw_rows[0]]
        lowered = {name.lower(): name for name in names if name}
        def pick(*keys: str) -> str:
            for key in keys:
                if key in lowered:
                    return lowered[key]
            return ""
        return {
            "group": pick("group", "groups", "组", "treatment", "处理"),
            "bio": pick("bio", "biological replicate", "biological replicates", "生物学重复"),
            "tech": pick("tech", "technical replicate", "technical replicates",
                         "技术重复", "field", "fov", "视野"),
            "value": pick("value", "values", "数值", "measurement", "measurements"),
        }

    def _superplot_column_config(self) -> PrismConfig:
        config = PrismConfig()
        if not hasattr(self, "_superplot_column_vars"):
            return config
        if getattr(self, "_superplot_layout_var", None) is not None and (
            self._superplot_layout_var.get() != "long"
        ):
            return config
        none = "(none)"
        mapping = {
            "group": "preset_group_column",
            "bio": "preset_bio_column",
            "tech": "preset_tech_column",
            "value": "preset_value_column",
        }
        for role, field_name in mapping.items():
            value = self._superplot_column_vars[role].get()
            setattr(config, field_name, "" if value in ("", none) else value)
        return config

    def _on_superplot_layout(self) -> None:
        self._sync_superplot_layout()
        self._refresh_superplot_from_raw()

    def _sync_superplot_layout(self) -> None:
        if not hasattr(self, "_superplot_columns"):
            return
        if self._superplot_layout_var.get() == "long":
            self._superplot_columns.pack(fill="x")
        else:
            self._superplot_columns.pack_forget()

    def _refresh_superplot_columns(self) -> None:
        if not hasattr(self, "_superplot_column_combos"):
            return
        names = self.column_names
        if not names and self.raw_rows:
            names = [str(cell).strip() if cell is not None else f"Column {i + 1}"
                     for i, cell in enumerate(self.raw_rows[0])]
            self.column_names = names
        guessed = self._guess_superplot_columns()
        none = "(none)"
        for role, box in self._superplot_column_combos.items():
            optional = role == "tech"
            box.configure(values=([none] if optional else []) + names)
            current = self._superplot_column_vars[role].get()
            if current not in names and current != none:
                fallback = guessed.get(role, "")
                self._superplot_column_vars[role].set(
                    fallback or (none if optional else "")
                )

    def _refresh_superplot_from_raw(self) -> None:
        if not self.raw_rows:
            return
        from .superplot import parse_table
        config = self._superplot_column_config()
        try:
            table = parse_table(self.raw_rows, config)
        except ValueError as exc:
            self.nested_suggested = False
            if hasattr(self, "_summary_label"):
                self._summary_label.configure(text=str(exc))
            self._sync_nested_hint()
            return
        self.group_names = list(table.groups)
        self.group_sizes = table.n_bio()
        self.nested_suggested = table.nested_suggested()
        self.table_layout = table.layout
        if hasattr(self, "_superplot_layout_var"):
            # Keep the user's layout choice when parse failed earlier; a
            # successful parse names the layout that actually read.
            if self._superplot_layout_var.get() != table.layout:
                self._superplot_layout_var.set(table.layout)
            self._sync_superplot_layout()
        self._refresh_superplot_columns()
        if hasattr(self, "_summary_label"):
            self._summary_label.configure(text=selection_banner(
                self.group_names, self.group_sizes, self.selection_label
            ))
        if hasattr(self, "_control_combo"):
            comparison_choices = ["All pairwise"] + self.group_names
            current = self._control_combo.get()
            self._control_combo.configure(values=comparison_choices)
            if current not in comparison_choices:
                self._comparison_auto = True
            self._sync_comparison()
        if hasattr(self, "_paired_check"):
            self._sync_paired_check()
        self._sync_nested_hint()

    def ask_convert_long_table(self) -> bool:
        from .superplot import LONG_CONVERT_PROMPT
        return bool(messagebox.askyesno("XSTARS SuperPlot", LONG_CONVERT_PROMPT, parent=self._root))

    def _sync_nested_hint(self) -> None:
        if not hasattr(self, "_nested_hint"):
            return
        text = self.nested_hint()
        self._nested_hint.configure(text=text)
        if text:
            self._nested_hint.grid()
        else:
            self._nested_hint.grid_remove()

    def ordinal_hint(self) -> str:
        """Why Auto runs the rank tests, while it does so on detected scores."""
        if not (
            self.looks_ordinal
            and self._selected_data_type() is DataType.AUTO
            and self._selected_method() is StatsMethod.AUTO
        ):
            return ""
        if self._grouped() and self._grouped_mode() is GroupedStats.TWO_WAY:
            return (
                "Ordinal data detected. Two-way ANOVA treats scores as measurements; "
                f"choose {GROUPED_STATS_LABELS[GroupedStats.PER_CLUSTER]} for rank tests."
            )
        parametric = "a t-test" if len(self.group_names) == 2 else "ANOVA"
        return (
            "Ordinal data detected, using rank tests. "
            f"Set Data type to Continuous for {parametric}."
        )

    def _sync_ordinal_hint(self) -> None:
        if not hasattr(self, "_ordinal_hint"):
            return  # widgets not built yet
        text = self.ordinal_hint()
        self._ordinal_hint.configure(text=text)
        if text:
            self._ordinal_hint.grid()
        else:
            self._ordinal_hint.grid_remove()

    def _sync_posthoc(self) -> None:
        self._sync_ordinal_hint()
        self._sync_nested_hint()
        if not hasattr(self, "_posthoc_combo"):
            return  # widgets not built yet
        options = [POSTHOC_LABELS[p] for p in self._posthoc_options()]
        if not options:
            self._posthoc_combo.configure(values=[], state="disabled")
            self._posthoc_var.set("")
            return
        self._posthoc_combo.configure(
            values=options, state="readonly" if len(options) > 1 else "disabled",
        )
        if not self._posthoc_picked or self._posthoc_var.get() not in options:
            self._posthoc_picked = False
            self._posthoc_var.set(options[0])

    def _on_posthoc_picked(self) -> None:
        self._posthoc_picked = True

    def _selected_posthoc(self) -> PostHoc:
        """The chosen post-hoc test; the recommended one is sent as Auto."""
        options = self._posthoc_options()
        chosen = _POSTHOC_BY_LABEL.get(self._posthoc_var.get())
        if not options or chosen is None or chosen is options[0]:
            return PostHoc.AUTO
        return chosen

    def _sync_error_space(self, preset_val: str) -> None:
        """Default to geometric space for qPCR and arithmetic space otherwise.

        The choice only changes qPCR chart display. Other presets stay on the
        arithmetic scale, so the control is disabled outside qPCR.
        """
        seen = getattr(self, "_error_space_seen_preset", None)
        if seen is not None and seen != preset_val:
            value = "log" if preset_val == "qpcr" else "linear"
            self._error_space_var.set(self._error_space_rev[value])
        self._error_space_seen_preset = preset_val
        enabled = preset_val == "qpcr"
        state = "readonly" if enabled else "disabled"
        self._data_control_states[self._error_space_combo] = state
        self._error_space_combo.configure(state=state if self.group_names else "disabled")

    def _on_qpcr_ref_toggle(self) -> None:
        if self._qpcr_ref_var.get():
            self._qpcr_format_frame.pack_forget()
        else:
            self._qpcr_format_frame.pack(fill="x", pady=2)
        self._sync_reference_rows()

    def _reference_row(self, ttk, parent, saved: str):
        """Reference protein / gene picker, shown for labeled rows only."""
        row = ttk.Frame(parent)
        ttk.Label(row, text="Reference:").pack(side="left")
        initial = saved if saved in self.row_labels else (
            find_reference(self.row_labels) if self.row_labels else ""
        )
        var = tk.StringVar(value=initial)
        combo = ttk.Combobox(
            row, textvariable=var, values=self.row_labels, state="readonly", width=20,
        )
        combo.pack(side="left", padx=(8, 0))
        return row, var, combo

    def _sync_reference_rows(self) -> None:
        for row, check, ref_var in (
            (self._wb_reference_row, self._wb_ref_check, self._wb_ref_var),
            (self._qpcr_reference_row, self._qpcr_ref_check, self._qpcr_ref_var),
        ):
            if self.row_labels and ref_var.get():
                row.pack(fill="x", padx=8, pady=2, after=check)
            else:
                row.pack_forget()

    def _reference_choice(self, ref_var, choice_var) -> str:
        """The chosen reference, or "" when the rows have no labels."""
        if not (self.row_labels and ref_var.get()):
            return ""
        return choice_var.get()

    def _cck8_doses(self) -> tuple[DoseHeaders | None, str]:
        """Concentrations in the headers, or None and the reason there are none."""
        try:
            return parse_dose_headers(
                self.group_names,
                exclude=[self._cck8_control_var.get(), self._cck8_blank_var.get()],
            ), ""
        except ValueError as exc:
            return None, str(exc)

    def _sync_cck8(self) -> None:
        """Offer the curve and IC50 only when the headers give concentrations."""
        if not self.group_names:
            return
        doses, reason = self._cck8_doses()
        if doses is None:
            self._cck8_curve_var.set(False)
            self._cck8_ic50_var.set(False)
            text = reason
        else:
            text = f"Concentrations: {doses.summary()}"
            if doses.skipped:
                text += f"\nNot fitted: {', '.join(doses.skipped)}"
        self._cck8_dose_label.configure(text=text)
        state = "disabled" if doses is None else "normal"
        self._cck8_curve_check.configure(state=state)
        self._cck8_ic50_check.configure(state=state)

        wells = (
            min(self.group_sizes.get(column, 0) for column in doses.columns)
            if doses is not None
            else 0
        )
        enough = wells >= MIN_BOX_WELLS
        if not enough:
            self._cck8_box_var.set(False)
        self._cck8_box_check.configure(state="normal" if enough else "disabled")

        curve = self._cck8_curve_var.get()
        if not curve:
            # At least one figure is drawn.
            self._cck8_groups_var.set(True)
        self._cck8_axis_frame.pack_forget()
        self._cck8_fit_frame.pack_forget()
        if curve:
            self._cck8_axis_frame.pack(fill="x")
        if curve or self._cck8_ic50_var.get():
            self._cck8_fit_frame.pack(fill="x")

        # A curve alone has no chart type; every other case offers all three.
        replaced = not self._cck8_groups_var.get() and self._exp_value_map.get(self._exp_var.get()) == "cck8"
        for radio in self._chart_radios:
            radio.configure(state="disabled" if replaced else "normal")

    def _toggle_export(self) -> None:
        state = (
            "normal"
            if self._export_var.get() and not self.hide_file_export
            else "disabled"
        )
        self._export_fmt_combo.configure(state=state if state == "disabled" else "readonly")
        self._export_dpi_combo.configure(state=state if state == "disabled" else "readonly")
        self._export_entry.configure(state=state)
        self._browse_btn.configure(state=state)

    def _update_export_ext(self) -> None:
        """Update file extension in path when format changes."""
        ext = self._export_fmt_labels.get(self._export_fmt_var.get(), "png")
        cur = self._export_path_var.get()
        if cur:
            from pathlib import Path
            p = Path(cur)
            self._export_path_var.set(str(p.with_suffix(f".{ext}")))

    def _browse_export(self) -> None:
        ext = self._export_fmt_labels.get(self._export_fmt_var.get(), "png")
        fmt_label = self._export_fmt_var.get()
        path = filedialog.asksaveasfilename(
            defaultextension=f".{ext}",
            filetypes=[(fmt_label, f"*.{ext}"), ("All files", "*.*")],
        )
        if path:
            self._export_path_var.set(path)

    def _on_reset(self) -> None:
        """Reset all settings to defaults and update the UI."""
        from .config import DEFAULT_SETTINGS_PATH
        if DEFAULT_SETTINGS_PATH.exists():
            DEFAULT_SETTINGS_PATH.unlink()
        defaults = PrismConfig()
        self._chart_var.set(defaults.chart_type.value)
        self._hidden_pairs.clear()
        self._update_bracket_summary()
        self._eb_var.set(defaults.error_bar.value)
        self._paired_var.set(defaults.paired)
        self._wb_matched_var.set(defaults.preset_wb_matched)
        self._wb_normalize_var.set(defaults.preset_wb_normalize.value)
        self._sync_wb_matched()
        self._data_type_var.set(DATA_TYPE_LABELS[defaults.data_type])
        self._method_var.set(self._method_labels[StatsMethod.AUTO])
        self._posthoc_picked = False
        self._ns_var.set(defaults.show_ns)
        self._annot_var.set(defaults.annotation_format.value)
        self._sync_annotation()
        self._grouped_var.set(False)
        self._grouped_stats_var.set(GROUPED_STATS_LABELS[GroupedStats.AUTO])
        self._swap_var.set(False)
        self._cluster_letters_var.set(False)
        self._on_grouped_toggle()  # also gives a column of numbers back to the groups
        self._theme.reset(defaults)
        self._title_var.set(defaults.title)
        self._ylabel_var.set(defaults.y_label)
        self._comparison_auto = True
        self._sync_comparison()
        self._sync_test_choices()
        self._output_stats_var.set(defaults.output_stats)
        self._output_data_var.set(defaults.output_data)

    def _on_ok(self) -> None:
        if not self.group_names:
            return
        control_sel = self._control_combo.get()
        control_group = None if control_sel == "All pairwise" else control_sel
        comparisons = (
            ComparisonMode.ALL_PAIRS if control_group is None
            else ComparisonMode.VS_CONTROL
        )

        # Resolve experiment preset
        exp_label = self._exp_var.get()
        exp_val = self._exp_value_map.get(exp_label, "none")
        exp_preset = ExperimentPreset(exp_val)
        grouped = self._grouped()

        # Collect preset-specific fields
        preset_control = ""
        preset_has_ref = False
        preset_reference_protein = ""
        preset_reference_gene = ""
        preset_input_fmt = "delta_ct"
        preset_blank = ""
        preset_readout = ViabilityReadout.VIABILITY
        preset_dose_figure = DoseFigure.GROUPS
        preset_fit_ic50 = False
        preset_dose_box = False
        preset_qpcr_error_space = QPCRErrorSpace.LINEAR
        preset_wb_matched = False
        preset_wb_normalize = WBNormalize.EACH_ROW
        if exp_val == "wb":
            preset_wb_matched = self._wb_matched()
            preset_wb_normalize = WBNormalize(self._wb_normalize_var.get())
            preset_control = self._wb_control_var.get()
            preset_has_ref = self._wb_ref_var.get()
            preset_reference_protein = self._reference_choice(
                self._wb_ref_var, self._wb_reference_var
            )
        elif exp_val == "qpcr":
            preset_control = self._qpcr_control_var.get()
            preset_has_ref = self._qpcr_ref_var.get()
            preset_reference_gene = self._reference_choice(
                self._qpcr_ref_var, self._qpcr_reference_var
            )
            if not preset_has_ref:
                preset_input_fmt = self._qpcr_format_var.get()
            preset_qpcr_error_space = QPCRErrorSpace(
                self._error_space_labels.get(self._error_space_var.get(), "log")
            )
        elif exp_val == "cck8":
            preset_control = self._cck8_control_var.get()
            blank_sel = self._cck8_blank_var.get()
            preset_blank = "" if blank_sel == "(none)" else blank_sel
            preset_readout = READOUT_LABELS[self._cck8_readout_var.get()]
            preset_dose_figure = DoseFigure.from_choices(
                self._cck8_groups_var.get(), self._cck8_curve_var.get()
            )
            preset_fit_ic50 = self._cck8_ic50_var.get()
            preset_dose_box = (
                preset_dose_figure.shows_curve and self._cck8_box_var.get()
            )
        simple = self._simple.fields(exp_val)
        preset_control = simple.pop("preset_control_group", preset_control)
        preset_blank = simple.pop("preset_blank_group", preset_blank)

        preset_dose_axis_scale = DoseAxisScale.AUTO
        preset_fit_method = FitMethod.AUTO
        if preset_dose_figure.shows_curve or preset_fit_ic50:
            axis_label = self._cck8_axis_scale_var.get()
            preset_dose_axis_scale = DoseAxisScale(
                self._cck8_axis_labels.get(axis_label, "auto")
            )
            fit_label = self._cck8_fit_method_var.get()
            preset_fit_method = FitMethod(self._cck8_fit_labels.get(fit_label, "auto"))

        self.result = PrismConfig(
            chart_type=ChartType(self._chart_var.get()),
            fig_width=self.config.fig_width,
            fig_height=self.config.fig_height,
            error_bar=ErrorBarType(self._eb_var.get()),
            paired=self._paired(),
            stats_method=self._selected_method(),
            data_type=self._selected_data_type(),
            posthoc=self._selected_posthoc(),
            show_ns=self._ns_var.get(),
            annotation_format=AnnotationFormat(self._annot_var.get()),
            grouped_chart=grouped,
            grouped_stats=_GROUPED_STATS_BY_LABEL.get(
                self._grouped_stats_var.get(), GroupedStats.AUTO
            ) if grouped else GroupedStats.AUTO,
            swap_factors=grouped and bool(self._swap_var.get()),
            cluster_letters=(
                grouped and self._grouped_mode() is GroupedStats.TWO_WAY
                and bool(self._cluster_letters_var.get())
            ),
            **self._theme.fields(self.config),
            control_group=control_group,
            comparisons=comparisons,
            hidden_comparisons=[
                list(pair) for pair in self._comparison_pairs()
                if frozenset(pair) in self._hidden_pairs
            ],
            title=self._title_var.get(),
            y_label=self._ylabel_var.get(),
            output_stats=self._output_stats_var.get(),
            output_data=self._output_data_var.get(),
            export_path=(
                self._export_path_var.get()
                if self._export_var.get() and not self.hide_file_export
                else ""
            ),
            export_format=self._export_fmt_labels.get(self._export_fmt_var.get(), "png"),
            export_dpi=int(self._export_dpi_var.get()),
            experiment_preset=exp_preset,
            preset_control_group=preset_control,
            preset_has_reference=preset_has_ref,
            preset_reference_protein=preset_reference_protein,
            preset_reference_gene=preset_reference_gene,
            preset_input_format=preset_input_fmt,
            preset_qpcr_error_space=preset_qpcr_error_space,
            preset_wb_matched=preset_wb_matched,
            preset_wb_normalize=preset_wb_normalize,
            preset_blank_group=preset_blank,
            preset_readout=preset_readout,
            preset_dose_figure=preset_dose_figure,
            preset_fit_ic50=preset_fit_ic50,
            preset_dose_box=preset_dose_box,
            preset_dose_axis_scale=preset_dose_axis_scale,
            preset_fit_method=preset_fit_method,
            **simple,
            preset_tech_aggregate=(
                TechAggregate(self._superplot_agg_var.get())
                if exp_preset is ExperimentPreset.SUPERPLOT
                else TechAggregate.MEAN
            ),
            preset_superplot_test=(
                SuperplotTest.NESTED
                if exp_preset is ExperimentPreset.SUPERPLOT and self._nested_var.get()
                else SuperplotTest.MEANS
            ),
            preset_superplot_bars=(
                bool(self._superplot_bars_var.get())
                if exp_preset is ExperimentPreset.SUPERPLOT
                else True
            ),
            preset_group_column=self._superplot_long_column("group", exp_preset),
            preset_bio_column=self._superplot_long_column("bio", exp_preset),
            preset_tech_column=self._superplot_long_column("tech", exp_preset),
            preset_value_column=self._superplot_long_column("value", exp_preset),
            check_updates=self._update_var.get(),
        )
        self.convert_long_table = False
        if exp_preset is ExperimentPreset.SUPERPLOT and self.raw_rows:
            from .superplot import parse_table
            try:
                parse_table(self.raw_rows, self.result)
            except ValueError as exc:
                messagebox.showerror("XSTARS SuperPlot", str(exc), parent=self._root)
                self.result = None
                return
        if (
            exp_preset is ExperimentPreset.SUPERPLOT
            and self.raw_rows
            and self._superplot_layout_var.get() == "long"
            and self._raw_looks_long()
        ):
            self.convert_long_table = self.ask_convert_long_table()
        # Persist settings for next session
        self.result.save()
        with suppress(OSError):
            save_last_run(self.result, self.group_names, bool(self.row_labels))
        self._root.destroy()

    def _superplot_column_value(self, role: str) -> str:
        value = self._superplot_column_vars[role].get()
        return "" if value in ("", "(none)") else value

    def _superplot_long_column(self, role: str, preset: ExperimentPreset) -> str:
        if preset is not ExperimentPreset.SUPERPLOT:
            return ""
        if self._superplot_layout_var.get() != "long":
            return ""
        return self._superplot_column_value(role)

    def _on_cancel(self) -> None:
        self._closed = True
        self.result = None
        self._root.destroy()


# Room left on screen for the menu bar, Dock or taskbar and the title bar.
_SCREEN_MARGIN = (40, 100)
# Below this the tabs no longer fit; the window may not get smaller.
_SMALLEST_WINDOW = (480, 420)


def fit_window_to_screen(
    root, width: int, height: int, min_width: int = 0
) -> tuple[int, int]:
    """Size a dialog to its content, at least *width* x *height*, within the screen.

    Sizes are in screen pixels, which grow with the display scaling, so the
    window is never larger than the screen. The user can resize it either way,
    down to a size where the tabs still fit (*min_width*); the tabs scroll.
    Returns the size that was set.
    """
    root.update_idletasks()
    screen_w = int(root.winfo_screenwidth()) - _SCREEN_MARGIN[0]
    screen_h = int(root.winfo_screenheight()) - _SCREEN_MARGIN[1]
    w = min(max(int(root.winfo_reqwidth()), width), screen_w)
    h = min(max(int(root.winfo_reqheight()), height), screen_h)
    smallest_w = max(_SMALLEST_WINDOW[0], int(min_width))
    root.minsize(min(smallest_w, w), min(_SMALLEST_WINDOW[1], h))
    root.resizable(True, True)
    x = max(0, (screen_w + _SCREEN_MARGIN[0] - w) // 2)
    y = max(0, (screen_h + _SCREEN_MARGIN[1] - h) // 3)
    root.geometry(f"{w}x{h}+{x}+{y}")
    return w, h


class TransformOnlyDialog:
    """The Transform Data window (called Transform Only before 1.8).

    Applies an experiment preset (optionally with statistics) or, from 1.8,
    turns a long table wide or a wide table long. Returns a ``PrismConfig``
    or ``None`` on cancel; a reshape rides on it as ``_reshape``.
    """

    MODE_LABELS = {
        "preset": "Experiment preset",
        reshape.LONG_TO_WIDE: "Long → wide",
        reshape.WIDE_TO_LONG: "Wide → long",
    }

    def __init__(
        self,
        group_names: list[str],
        group_sizes: dict[str, int],
        base_config: PrismConfig | None = None,
        table: Sequence[Sequence[Any]] | None = None,
    ) -> None:
        self.group_names = group_names
        self.group_sizes = group_sizes
        saved = PrismConfig.load()
        self.config = base_config if base_config is not None else saved
        self.result: PrismConfig | None = None
        self.table = [list(row) for row in table] if table else None
        self._long = self.table is not None and reshape.looks_long(self.table)

    def show(self) -> PrismConfig | None:
        if HAS_TTKB:
            self._root = ttkb.Window(
                title="XSTARS — Transform Data",
                themename="cosmo",
                resizable=(False, False),
                minsize=(460, 400),
            )
        else:
            self._root = tk.Tk()
            self._root.title("XSTARS — Transform Data")
            self._root.resizable(False, False)
            self._root.minsize(420, 380)
        self._build_ui()
        self._root.grab_set()
        self._root.mainloop()
        return self.result

    def _build_ui(self) -> None:
        root = self._root
        pad = {"padx": 10, "pady": 5}

        if HAS_TTKB:
            ttk = ttkb
        else:
            from tkinter import ttk as ttk

        # --- Data summary ---
        summary_frame = ttk.Labelframe(root, text="Detected Data", padding=8)
        summary_frame.pack(fill="x", **pad)
        self._summary_var = tk.StringVar()
        ttk.Label(
            summary_frame, textvariable=self._summary_var, wraplength=380
        ).pack(anchor="w")

        # --- What to do (from 1.8: long ↔ wide next to the presets) ---
        self._mode_var = tk.StringVar(
            value=reshape.LONG_TO_WIDE if self._long else "preset"
        )
        if self.table is not None:
            mode_frame = ttk.Labelframe(root, text="Transform", padding=6)
            mode_frame.pack(fill="x", **pad)
            for mode, label in self.MODE_LABELS.items():
                ttk.Radiobutton(
                    mode_frame, text=label, variable=self._mode_var, value=mode,
                ).pack(side="left", padx=8)
        self._body = ttk.Frame(root)
        self._body.pack(fill="x")
        self._preset_part = ttk.Frame(self._body)
        self._build_reshape_parts(ttk, pad)

        # --- Experiment Preset ---
        exp_frame = ttk.Labelframe(self._preset_part, text="Experiment Type", padding=6)
        exp_frame.pack(fill="x", **pad)

        self._exp_var = tk.StringVar(value=self.config.experiment_preset.value)
        exp_labels = PRESET_LABELS
        exp_combo = ttk.Combobox(
            exp_frame,
            textvariable=self._exp_var,
            values=[exp_labels[ep] for ep in ExperimentPreset],
            state="readonly", width=28,
        )
        exp_combo.pack(fill="x", padx=8, pady=4)
        self._exp_value_map = {exp_labels[ep]: ep.value for ep in ExperimentPreset}
        self._exp_label_map = {ep.value: exp_labels[ep] for ep in ExperimentPreset}
        self._exp_var.set(self._exp_label_map.get(self.config.experiment_preset.value, "None"))

        # -- WB sub-frame --
        self._wb_frame = ttk.Frame(exp_frame)
        ttk.Label(self._wb_frame, text="Control group:").pack(anchor="w", padx=8)
        self._wb_control_var = tk.StringVar(
            value=self.config.preset_control_group or (self.group_names[0] if self.group_names else "")
        )
        ttk.Combobox(
            self._wb_frame, textvariable=self._wb_control_var,
            values=self.group_names, state="readonly", width=24,
        ).pack(fill="x", padx=8, pady=2)
        self._wb_ref_var = tk.BooleanVar(value=self.config.preset_has_reference)
        ttk.Checkbutton(
            self._wb_frame, text="Has reference protein (e.g. GAPDH)",
            variable=self._wb_ref_var,
        ).pack(anchor="w", padx=8)

        # -- qPCR sub-frame --
        self._qpcr_frame = ttk.Frame(exp_frame)
        ttk.Label(self._qpcr_frame, text="Control group:").pack(anchor="w", padx=8)
        self._qpcr_control_var = tk.StringVar(
            value=self.config.preset_control_group or (self.group_names[0] if self.group_names else "")
        )
        ttk.Combobox(
            self._qpcr_frame, textvariable=self._qpcr_control_var,
            values=self.group_names, state="readonly", width=24,
        ).pack(fill="x", padx=8, pady=2)
        self._qpcr_ref_var = tk.BooleanVar(value=self.config.preset_has_reference)
        ttk.Checkbutton(
            self._qpcr_frame, text="Has reference gene (e.g. GAPDH)",
            variable=self._qpcr_ref_var,
            command=self._on_qpcr_ref_toggle,
        ).pack(anchor="w", padx=8)
        self._qpcr_format_frame = ttk.Frame(self._qpcr_frame)
        self._qpcr_format_var = tk.StringVar(value=self.config.preset_input_format)
        ttk.Radiobutton(
            self._qpcr_format_frame, text="ΔCt (pre-computed)",
            variable=self._qpcr_format_var, value="delta_ct",
        ).pack(anchor="w", padx=8)
        ttk.Radiobutton(
            self._qpcr_format_frame, text="Raw Ct (target + reference rows)",
            variable=self._qpcr_format_var, value="raw_ct",
        ).pack(anchor="w", padx=8)
        self._on_qpcr_ref_toggle()

        # -- CCK-8 sub-frame --
        self._cck8_frame = ttk.Frame(exp_frame)
        ttk.Label(self._cck8_frame, text="Control group:").pack(anchor="w", padx=8)
        self._cck8_control_var = tk.StringVar(
            value=self.config.preset_control_group or (self.group_names[0] if self.group_names else "")
        )
        ttk.Combobox(
            self._cck8_frame, textvariable=self._cck8_control_var,
            values=self.group_names, state="readonly", width=24,
        ).pack(fill="x", padx=8, pady=2)
        ttk.Label(self._cck8_frame, text="Blank group:").pack(anchor="w", padx=8)
        blank_choices = ["(none)"] + list(self.group_names)
        self._cck8_blank_var = tk.StringVar(
            value=self.config.preset_blank_group or "(none)"
        )
        ttk.Combobox(
            self._cck8_frame, textvariable=self._cck8_blank_var,
            values=blank_choices, state="readonly", width=24,
        ).pack(fill="x", padx=8, pady=2)
        ttk.Label(self._cck8_frame, text="Readout:").pack(anchor="w", padx=8)
        self._cck8_readout_var = tk.StringVar(
            value=_readout_label(self.config.preset_readout)
        )
        ttk.Combobox(
            self._cck8_frame, textvariable=self._cck8_readout_var,
            values=list(READOUT_LABELS), state="readonly", width=24,
        ).pack(fill="x", padx=8, pady=2)

        # -- ELISA sub-frame --
        self._elisa_frame = ttk.Frame(exp_frame)
        ttk.Label(
            self._elisa_frame,
            text="Use the ELISA button.",
            foreground="gray",
        ).pack(anchor="w", padx=8)

        from .application.analysis import guess_blank, guess_control

        names = list(self.group_names)
        self._simple = SimplePresetControls(
            ttk, exp_frame, self.config, names,
            lambda: guess_control(names) if names else "", lambda: guess_blank(names),
        )

        # Wire up preset switching
        self._exp_var.trace_add("write", lambda *_: self._on_preset_change())
        self._on_preset_change()

        # --- Options ---
        opts_frame = ttk.Labelframe(self._preset_part, text="Options", padding=6)
        opts_frame.pack(fill="x", **pad)

        self._stats_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            opts_frame, text="Include statistics summary",
            variable=self._stats_var,
        ).pack(anchor="w", padx=8)

        # --- OK / Cancel ---
        btn_frame = ttk.Frame(root)
        btn_frame.pack(fill="x", padx=10, pady=(5, 10))
        if HAS_TTKB:
            ttkb.Button(
                btn_frame, text="OK", command=self._on_ok,
                bootstyle="success", width=10,
            ).pack(side="right", padx=4)
            ttkb.Button(
                btn_frame, text="Cancel", command=self._on_cancel,
                bootstyle="secondary", width=10,
            ).pack(side="right", padx=4)
        else:
            ttk.Button(btn_frame, text="OK", command=self._on_ok).pack(
                side="right", padx=4
            )
            ttk.Button(btn_frame, text="Cancel", command=self._on_cancel).pack(
                side="right", padx=4
            )

        self._mode_var.trace_add("write", lambda *_: self._on_mode_change())
        self._on_mode_change()

    # -- long ↔ wide ---------------------------------------------------

    def _build_reshape_parts(self, ttk: Any, pad: dict[str, int]) -> None:
        headers = reshape.headers_of(self.table) if self.table else []
        # Two columns with the same name stay apart in the lists.
        self._column_names = [
            f"{name} ({index + 1})" if headers.count(name) > 1 else name
            for index, name in enumerate(headers)
        ]
        none = "(none)"
        try:
            layout = reshape.guess_long_layout(self.table) if self.table else None
        except ValueError:
            layout = None

        def name(column: int | None) -> str:
            return self._column_names[column] if column is not None else none

        self._long_part = ttk.Labelframe(self._body, text="Long → Wide", padding=6)
        self._long_part.columnconfigure(1, weight=1)
        self._long_vars: dict[str, tk.StringVar] = {}
        roles = [
            ("groups", "Groups:", False),
            ("values", "Values:", False),
            ("rows", "Row names:", True),
            ("pair_by", "Pair rows by:", True),
            ("bio", "Biological replicate:", True),
            ("tech", "Technical replicate:", True),
        ]
        for row, (role, text, optional) in enumerate(roles):
            column = getattr(layout, role) if layout is not None else None
            if column is None and not optional and self._column_names:
                column = len(self._column_names) - 1 if role == "values" else 0
            var = tk.StringVar(value=name(column))
            self._long_vars[role] = var
            ttk.Label(self._long_part, text=text).grid(
                row=row, column=0, sticky="w", padx=8, pady=2)
            ttk.Combobox(
                self._long_part, textvariable=var, state="readonly", width=24,
                values=([none] if optional else []) + self._column_names,
            ).grid(row=row, column=1, sticky="ew", padx=8, pady=2)

        self._wide_part = ttk.Labelframe(self._body, text="Wide → Long", padding=6)
        self._names_var = tk.BooleanVar(
            value=bool(self.table) and reshape.first_column_is_names(self.table)
        )
        ttk.Checkbutton(
            self._wide_part, text="First column is row names", variable=self._names_var,
        ).pack(anchor="w", padx=8)
        self._replicate_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            self._wide_part, text="Add replicate number", variable=self._replicate_var,
        ).pack(anchor="w", padx=8)
        self._superplot_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            self._wide_part,
            text="Second row is the biological replicate ID",
            variable=self._superplot_var,
        ).pack(anchor="w", padx=8)
        self._pad = pad

    def _on_mode_change(self) -> None:
        mode = self._mode_var.get()
        parts = {
            "preset": self._preset_part,
            reshape.LONG_TO_WIDE: self._long_part,
            reshape.WIDE_TO_LONG: self._wide_part,
        }
        for part in parts.values():
            part.pack_forget()
        if mode == "preset":
            parts[mode].pack(fill="x")
        else:
            parts[mode].pack(fill="x", **self._pad)
        if mode == "preset" or self.table is None:
            self._summary_var.set("  |  ".join(
                f"{g}: n={self.group_sizes.get(g, 0)}" for g in self.group_names
            ))
        else:
            rows = sum(
                1 for row in self.table[1:]
                if not all(reshape.is_blank(cell) for cell in row)
            )
            self._summary_var.set(f"{rows} rows × {len(self.table[0])} columns")

    def _reshape_choice(self) -> reshape.ReshapeChoice:
        mode = self._mode_var.get()
        if mode == reshape.WIDE_TO_LONG:
            return reshape.ReshapeChoice(
                mode, first_column_names=self._names_var.get(),
                replicate=self._replicate_var.get(),
                superplot=self._superplot_var.get(),
            )
        index = {name: i for i, name in enumerate(self._column_names)}
        picked = {role: index.get(var.get()) for role, var in self._long_vars.items()}
        if picked["groups"] is None or picked["values"] is None:
            raise ValueError("Choose the Groups and Values columns.")
        layout = reshape.LongLayout(
            groups=picked["groups"], values=picked["values"],
            rows=picked["rows"], pair_by=picked["pair_by"],
            bio=picked.get("bio"), tech=picked.get("tech"),
        )
        used = layout.columns()
        if len(set(used)) != len(used):
            raise ValueError("Choose a different column for each role.")
        return reshape.ReshapeChoice(mode, layout=layout)

    def _on_preset_change(self) -> None:
        label = self._exp_var.get()
        val = self._exp_value_map.get(label, "none")
        simple = self._simple.frames()
        for frame in (self._wb_frame, self._qpcr_frame, self._cck8_frame, self._elisa_frame,
                      *simple.values()):
            frame.pack_forget()
        if val == "wb":
            self._wb_frame.pack(fill="x", pady=4)
        elif val == "qpcr":
            self._qpcr_frame.pack(fill="x", pady=4)
        elif val == "cck8":
            self._cck8_frame.pack(fill="x", pady=4)
        elif val == "elisa":
            self._elisa_frame.pack(fill="x", pady=4)
        elif val in simple:
            simple[val].pack(fill="x", pady=4)

    def _on_qpcr_ref_toggle(self) -> None:
        if self._qpcr_ref_var.get():
            self._qpcr_format_frame.pack_forget()
        else:
            self._qpcr_format_frame.pack(fill="x", pady=2)

    def _on_ok(self) -> None:
        if self._mode_var.get() != "preset":
            try:
                choice = self._reshape_choice()
            except ValueError as exc:
                messagebox.showwarning("XSTARS", str(exc), parent=self._root)
                return
            self.result = PrismConfig.load()
            self.result._reshape = choice  # type: ignore[attr-defined]
            self.result._include_stats = False  # type: ignore[attr-defined]
            self._root.destroy()
            return
        exp_label = self._exp_var.get()
        exp_val = self._exp_value_map.get(exp_label, "none")
        exp_preset = ExperimentPreset(exp_val)

        preset_control = ""
        preset_has_ref = False
        preset_input_fmt = "delta_ct"
        preset_blank = ""
        preset_readout = ViabilityReadout.VIABILITY
        if exp_val == "wb":
            preset_control = self._wb_control_var.get()
            preset_has_ref = self._wb_ref_var.get()
        elif exp_val == "qpcr":
            preset_control = self._qpcr_control_var.get()
            preset_has_ref = self._qpcr_ref_var.get()
            if not preset_has_ref:
                preset_input_fmt = self._qpcr_format_var.get()
        elif exp_val == "cck8":
            preset_control = self._cck8_control_var.get()
            blank_sel = self._cck8_blank_var.get()
            preset_blank = "" if blank_sel == "(none)" else blank_sel
            preset_readout = READOUT_LABELS[self._cck8_readout_var.get()]
        simple = self._simple.fields(exp_val)
        preset_control = simple.pop("preset_control_group", preset_control)
        preset_blank = simple.pop("preset_blank_group", preset_blank)

        # Build a config that inherits saved theme/chart settings
        saved = PrismConfig.load()
        self.result = PrismConfig(
            # Inherit display settings from saved config
            chart_type=saved.chart_type,
            canvas_mode=saved.canvas_mode,
            bar_width=saved.bar_width,
            y_axis_scale=saved.y_axis_scale,
            fig_width=saved.fig_width,
            fig_height=saved.fig_height,
            error_bar=saved.error_bar,
            show_points=saved.show_points,
            bracket_feet=saved.bracket_feet,
            paired=saved.paired,
            show_ns=saved.show_ns,
            annotation_format=saved.annotation_format,
            journal_preset=saved.journal_preset,
            base_theme=saved.base_theme,
            palette_preset=saved.palette_preset,
            journal_palette=saved.journal_palette,
            palette=saved.palette,
            figure_style=saved.figure_style,
            frame=saved.frame,
            figure_size=saved.figure_size,
            y_label=saved.y_label,
            title=saved.title,
            # Preset fields from this dialog
            experiment_preset=exp_preset,
            preset_control_group=preset_control,
            preset_has_reference=preset_has_ref,
            preset_input_format=preset_input_fmt,
            preset_blank_group=preset_blank,
            preset_readout=preset_readout,
            **simple,
        )
        # Stash stats preference as a transient attribute
        self.result._include_stats = self._stats_var.get()  # type: ignore[attr-defined]
        self._root.destroy()

    def _on_cancel(self) -> None:
        self.result = None
        self._root.destroy()
