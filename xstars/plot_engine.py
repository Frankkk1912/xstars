"""Generate publication-quality figures (bar+scatter, violin, line)."""

from __future__ import annotations

import os
import sys
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator


def _use_agg_when_tkinter_is_missing() -> None:
    """Keep pyplot importable on a core install that has no Tk.

    Windows and macOS Excel hosts ship tkinter, so this leaves matplotlib's
    own backend choice alone. An explicit ``MPLBACKEND``, a backend that is
    already Agg, or an already-imported pyplot is also left alone.
    """
    if os.environ.get("MPLBACKEND") or "matplotlib.pyplot" in sys.modules:
        return
    backend = str(matplotlib.rcParams["backend"]).lower()
    if backend == "agg" or backend.endswith("backend_agg"):
        return
    try:
        import_module("tkinter")
    except ImportError:
        matplotlib.use("Agg")


# seaborn imports pyplot. XSTARS itself does not use it: see ``new_figure``.
_use_agg_when_tkinter_is_missing()

import seaborn as sns  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.cbook import boxplot_stats  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from matplotlib.axes import Axes

from . import annotations as ann
from .config import (
    AnnotationFormat,
    BarWidth,
    BaseTheme,
    CanvasMode,
    ChartType,
    DoseAxisScale,
    ErrorBarType,
    ExperimentPreset,
    JournalPalette,
    JournalPreset,
    LookVersion,
    PrismConfig,
    QPCRErrorSpace,
    YAxisScale,
)
from .figure_parts import (
    beeswarm,
    fit_canvas_to_plot,
    nice_axis,
    place_plot,
    text_width_pt,
    violin_density,
    wrap_label,
)
from .look import Look, look_for
from .provenance import analysis_provenance, attach, savefig_options
from .stats_engine import StatsResult
from .styles import JOURNAL_PALETTES, STYLE_LOCK, figure_style, get_journal_figsize

# The XSTARS palette starts with the control's gray; single-color charts
# skip it.
CONTROL_GRAY = JOURNAL_PALETTES[JournalPalette.XSTARS][0]


def new_figure(
    figsize: tuple[float, float], dpi: float | None = None
) -> tuple[Figure, Axes]:
    """A figure with one plot area, outside pyplot.

    It works in any thread, opens no window and is freed once unused.
    pyplot would keep every figure until closed and needs the main thread
    with a screen backend such as macOS's.
    """
    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    return fig, fig.subplots()


def style_for(config: PrismConfig) -> AbstractContextManager[None]:
    """The theme, fonts and text color *config*'s figure is built under."""
    look = look_for(config)
    if config.look_version is LookVersion.V1_5:
        return figure_style(
            config.journal_preset,
            config.base_theme,
            named_fonts=look.named_fonts,
            ink=look.ink,
            size_rc=dict(look.size_rc),
        )
    # From 1.6 the size replaces the journal typography and the frame the
    # base theme.
    return figure_style(
        JournalPreset.NONE,
        BaseTheme.CLASSIC,
        named_fonts=look.named_fonts,
        ink=look.ink,
        size_rc={**look.size_rc, "axes.spines.top": config.frame,
                 "axes.spines.right": config.frame},
    )


# Text stays text in vector files (from 1.7): TrueType fonts in PDF and EPS
# instead of Type 3 drawings, and <text> elements in SVG instead of outlines,
# so labels can be edited in Illustrator, Inkscape or XLUMEN.
EDITABLE_TEXT_RC = {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}


def export_figure(fig: Figure, path: str, dpi: int = 300) -> None:
    """Save the full canvas. Format is inferred from extension by matplotlib.

    The file gets the figure's provenance and data fingerprint (see
    ``xstars.provenance``), and vector formats keep their text editable.
    """
    options = {**_canvas_bounds(fig, dpi), **savefig_options(fig, path)}
    # Older figures name no font, so the global settings must hold still.
    with STYLE_LOCK:
        try:
            with matplotlib.rc_context(EDITABLE_TEXT_RC):
                fig.savefig(path, **options)
        except (RuntimeError, ValueError, OSError):
            if not str(path).lower().endswith((".pdf", ".eps", ".ps")):
                raise
            # A font TrueType embedding cannot handle: keep the 1.6 output.
            fig.savefig(path, **options)


def canvas_export_options(fig: Figure, dpi: int = 200) -> dict[str, Any]:
    """``savefig`` options for the PNG xlwings writes for a worksheet picture.

    The full canvas, plus the figure's fingerprint and provenance in PNG text
    chunks (from 1.7), which Excel keeps inside the workbook.
    """
    return {**_canvas_bounds(fig, dpi), **savefig_options(fig, "picture.png")}


def _canvas_bounds(fig: Figure, dpi: int) -> dict[str, Any]:
    # A Bbox also defeats a caller's global savefig.bbox='tight'. None would
    # fall back to that rcParam, and xlwings defaults to tight cropping.
    return {"bbox_inches": fig.bbox_inches, "dpi": dpi}


# Fit-data mode: space kept between the top bracket label and the title.
_TOP_PAD_ABOVE_AXIS_PT = 4.0

# Plot-area width per group in Panel mode, in inches.
PANEL_BAR_WIDTH_IN = {
    BarWidth.NARROW: 0.5,
    BarWidth.MEDIUM: 0.7,
    BarWidth.WIDE: 0.9,
}


def resolve_figsize(config: PrismConfig) -> tuple[float, float]:
    """Starting canvas size: configured, or the journal preset's.

    Fixed mode keeps it. Panel mode keeps the height, and ``fit_canvas``
    sets the width from the number of groups.
    """
    journal_size = get_journal_figsize(config.journal_preset)
    defaults = PrismConfig()
    size = (
        journal_size
        if journal_size
        and config.fig_width == defaults.fig_width
        and config.fig_height == defaults.fig_height
        else (config.fig_width, config.fig_height)
    )
    if not all(np.isfinite(value) and value > 0 for value in size):
        raise ValueError("Figure width and height must be finite positive numbers.")
    return size


def _nice_tops(bottom: float, top: float) -> list[tuple[float, float]]:
    """(candidate top, step) pairs near *top* that give 3-7 tick intervals.

    Steps are 1, 2, 2.5 or 5 times a power of ten; each step offers the tick
    just below and just above *top*.
    """
    span = top - bottom
    magnitude = int(np.floor(np.log10(span))) if span > 0 else 0
    found = []
    for exponent in range(magnitude - 2, magnitude + 2):
        for mantissa in (1.0, 2.0, 2.5, 5.0):
            step = mantissa * 10.0**exponent
            for candidate in (np.floor(top / step + 1e-9), np.ceil(top / step - 1e-9)):
                candidate = float(candidate * step)
                if 3 <= (candidate - bottom) / step <= 7:
                    found.append((candidate, step))
    return found


def _apply_top(ax: Axes, bottom: float, choice: tuple[float, float] | None, top: float) -> float:
    if choice is None:
        ax.set_ylim(bottom, top)
        return top
    ax.set_ylim(bottom, choice[0])
    ax.yaxis.set_major_locator(MultipleLocator(choice[1]))
    return choice[0]


def _round_up_to_tick(ax: Axes, bottom: float, top: float) -> float:
    """Raise the y-limit to the lowest round value at or above *top*.

    Ticks the axis at the chosen step so the axis line ends on a label.
    Ties go to the larger step (fewer ticks).
    """
    above = [c for c in _nice_tops(bottom, top) if c[0] >= top - 1e-12]
    choice = min(above, key=lambda c: (c[0], -c[1]), default=None)
    return _apply_top(ax, bottom, choice, top)


def _scale_to_data(ax: Axes, fill: float = 0.8) -> float:
    """Set a round y-limit so the data fills about *fill* of the axis.

    The tallest value (bars, error bars, points) keeps at least 5% headroom.
    """
    bottom = ax.get_ylim()[0]
    data_max = float(ax.dataLim.y1)
    target = bottom + (data_max - bottom) / fill
    minimum = bottom + (data_max - bottom) * 1.05
    usable = [c for c in _nice_tops(bottom, target) if c[0] >= minimum]
    choice = min(usable, key=lambda c: (abs(c[0] - target), -c[1]), default=None)
    return _apply_top(ax, bottom, choice, max(target, minimum))


def _grow_top(fig: Figure, ax: Axes, extra_pt: float) -> None:
    """Add *extra_pt* above the plot area without changing its size."""
    width, height = fig.get_size_inches()
    position = ax.get_position()
    new_height = height + extra_pt / 72.0
    fig.set_size_inches(width, new_height)
    ax.set_position((
        position.x0, position.y0 * height / new_height,
        position.width, position.height * height / new_height,
    ))
    if ax.get_title():
        ax.set_title(ax.get_title(), y=1.0 + extra_pt / 72.0 / (position.height * height))


def _room_above_pt(ax: Axes, data_top: float) -> float:
    """Physical space between *data_top* and the top of the y-axis."""
    bottom, top = ax.get_ylim()
    height_pt = ax.bbox.height * 72.0 / ax.figure.dpi
    return (top - data_top) / (top - bottom) * height_pt


def _fit_panel_width(fig: Figure, ax: Axes, plot_width_in: float) -> None:
    """Set the canvas width so the plot area is *plot_width_in* wide."""
    for _ in range(4):
        width, height = fig.get_size_inches()
        new_width = plot_width_in + width * (1.0 - ax.get_position().width)
        if abs(new_width - width) < 1e-3:
            return
        fig.set_size_inches(new_width, height)
        fig.tight_layout()


def fit_canvas(
    fig: Figure,
    ax: Axes,
    config: PrismConfig,
    band_pt: float = 0.0,
    data_limits: tuple[float, float] | None = None,
    n_groups: int | None = None,
) -> tuple[float, float]:
    """Final layout: size the canvas and make room for brackets.

    Fixed keeps the canvas size. Panel keeps the height and sets the width
    so every group gets the same plot-area width (``bar_width``); charts
    without groups keep the configured width. In both, *band_pt* of
    brackets fit inside the height by extending the y-axis to a round
    tick. The height only grows when brackets would leave the data under
    20% of the plot.

    Returns the (bottom, data top) limits the brackets are placed above.
    """
    panel_width_in = (
        n_groups * PANEL_BAR_WIDTH_IN[config.bar_width]
        if config.canvas_mode is CanvasMode.PANEL and n_groups
        else None
    )

    def settle() -> None:
        fig.tight_layout()
        if panel_width_in is not None:
            _fit_panel_width(fig, ax, panel_width_in)

    settle()
    bottom, data_top = data_limits or ax.get_ylim()
    if band_pt <= 0:
        return bottom, data_top
    span = data_top - bottom
    for _ in range(4):
        height_pt = ax.bbox.height * 72.0 / fig.dpi
        share = band_pt / height_pt
        if share > 0.8:
            width, height = fig.get_size_inches()
            fig.set_size_inches(width, height + (band_pt / 0.8 - height_pt) / 72.0)
            settle()
            continue
        _round_up_to_tick(ax, bottom, bottom + span / (1.0 - share))
        settle()
        if _room_above_pt(ax, data_top) >= band_pt - 0.01:
            break
    return bottom, data_top


# Grouped charts: inches per position (a bar, box or violin, or the space
# between two clusters).
_GROUPED_SLOT_WIDTH = {
    ChartType.BAR_SCATTER: 0.26,
    ChartType.BOX: 0.30,
    ChartType.VIOLIN: 0.34,
}


class PlotEngine:
    """Create a figure from wide-format data + stats results."""

    def __init__(self, config: PrismConfig | None = None) -> None:
        self.config = config or PrismConfig()
        self.look = look_for(self.config)
        # Grouped chart: the series (color) of each position, None in the
        # gaps between clusters. None otherwise: one color per position.
        self._slot_series: list[int | None] | None = None

    def plot(
        self,
        df_wide: pd.DataFrame,
        stats_result: StatsResult | None = None,
    ) -> Figure:
        """Dispatch to the correct chart builder and return the Figure.

        The figure carries its provenance for ``export_figure``.
        """
        figure = self._plot(df_wide, stats_result)
        return attach(figure, analysis_provenance(self.config, stats_result))

    def _plot(
        self,
        df_wide: pd.DataFrame,
        stats_result: StatsResult | None = None,
    ) -> Figure:
        cfg = self.config

        # IC50 dose-response mode: bypass normal chart builders
        if cfg.ic50_fit_info is not None:
            return self._dose_response_figure(df_wide)
        if cfg.grouped_chart:
            return self._grouped_figure(df_wide, stats_result)
        table = getattr(cfg, "superplot_data", None) or df_wide.attrs.get("superplot")
        if table is not None:
            return self._superplot_figure(df_wide, stats_result, table)
        if self.look.sized_plot:
            return self._sized_figure(df_wide, stats_result)

        chart_builders = {
            ChartType.BAR_SCATTER: self._bar_scatter,
            ChartType.VIOLIN: self._violin,
            ChartType.LINE: self._line,
        }
        builder = chart_builders[cfg.chart_type]

        with style_for(cfg):
            fig, ax = new_figure(self._resolve_figsize())
            long_df = df_wide.melt(var_name="Group", value_name="Value").dropna(
                subset=["Value"]
            )
            builder(ax, long_df, df_wide)

            # Labels
            ax.set_xlabel(cfg.x_label)
            ax.set_ylabel(cfg.y_label)
            if cfg.title:
                ax.set_title(cfg.title)

            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=False))
            self._layout_with_brackets(fig, ax, long_df, stats_result)

        return fig

    def _layout_with_brackets(
        self,
        fig: Figure,
        ax: Axes,
        long_df: pd.DataFrame,
        stats_result: StatsResult | None,
    ) -> None:
        """Fit the canvas, then draw brackets in the space it reserved."""
        cfg = self.config
        n_groups = int(long_df["Group"].nunique())
        # Width first: bracket rows depend on where the groups sit.
        fit_canvas(fig, ax, cfg, n_groups=n_groups)
        plan = (
            ann.plan_brackets(ax, long_df, stats_result, cfg)
            if stats_result is not None
            else None
        )
        if cfg.y_axis_scale is YAxisScale.FIT_DATA:
            self._brackets_above_data(fig, ax, long_df, stats_result, n_groups)
            return
        if plan is None:
            return
        limits = fit_canvas(fig, ax, cfg, plan.band_pt, n_groups=n_groups)
        # Tick labels can change width after the y-axis grows, shifting the
        # groups slightly; re-measure and refit if that changes the rows.
        final = ann.plan_brackets(ax, long_df, cast(StatsResult, stats_result), cfg)
        assert final is not None
        if final.lanes != plan.lanes:
            limits = fit_canvas(fig, ax, cfg, final.band_pt, limits, n_groups)
        ann.draw_brackets(ax, final, limits[1])
        ann.record_layout(ax, final, limits[1])

    def _brackets_above_data(
        self,
        fig: Figure,
        ax: Axes,
        long_df: pd.DataFrame,
        stats_result: StatsResult | None,
        n_groups: int,
    ) -> None:
        """Fit-data y-axis: brackets never shrink the bars.

        The y-axis is scaled to the data alone. Brackets start just above
        the tallest value; any that do not fit under the axis top continue
        above it, and the canvas grows by that amount.
        """
        cfg = self.config
        _scale_to_data(ax)
        fit_canvas(fig, ax, cfg, n_groups=n_groups)
        if stats_result is None:
            return
        plan = ann.plan_brackets(ax, long_df, stats_result, cfg)
        if plan is None:
            return
        data_top = float(ax.dataLim.y1)
        # Brackets reaching above the axis top, in points (negative: room left)
        above_pt = plan.band_pt - _room_above_pt(ax, data_top)
        if ax.get_title():
            # The title sits just above the axis: lift it over the brackets.
            if above_pt > 0:
                _grow_top(fig, ax, above_pt + _TOP_PAD_ABOVE_AXIS_PT)
        elif above_pt > _TOP_PAD_ABOVE_AXIS_PT:
            _grow_top(fig, ax, above_pt)
        ann.draw_brackets(ax, plan, data_top)
        ann.record_layout(ax, plan, data_top, warn=False)

    # ------------------------------------------------------------------
    # Chart types
    # ------------------------------------------------------------------

    def _bar_scatter(
        self,
        ax: Axes,
        long_df: pd.DataFrame,
        df_wide: pd.DataFrame,
    ) -> None:
        cfg, look = self.config, self.look
        groups = list(df_wide.columns)

        if self._qpcr_log_display():
            self._qpcr_bars(ax, df_wide, groups)
        else:
            sns.barplot(
                data=long_df,
                x="Group",
                y="Value",
                hue="Group",
                order=groups,
                hue_order=groups,
                palette=cfg.palette[: len(groups)],
                saturation=look.fill_saturation,
                errorbar=self._error_interval,
                capsize=look.bar_cap_share,
                err_kws={
                    "color": look.bar_error_color,
                    "linewidth": look.bar_error_width_scale
                    * matplotlib.rcParams["lines.linewidth"],
                },
                edgecolor=look.edge_color,
                linewidth=look.edge_width,
                ax=ax,
                alpha=look.fill_alpha,
                legend=False,
            )

        if cfg.show_points:
            self._strip_points(ax, long_df, groups)

    def _superplot_figure(
        self,
        df_wide: pd.DataFrame,
        stats_result: StatsResult | None,
        table: Any,
    ) -> Figure:
        """SuperPlot: small technical points, large biological-replicate means."""
        cfg = self.config
        with style_for(cfg):
            fig, ax = new_figure(self._resolve_figsize())
            self._superplot(ax, df_wide, table)
            ax.set_xlabel(cfg.x_label)
            ax.set_ylabel(cfg.y_label)
            if cfg.title:
                ax.set_title(cfg.title)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=False))
            long_df = self._superplot_long(table)
            self._layout_with_brackets(fig, ax, long_df, stats_result)
        return fig

    def _superplot_long(self, table: Any) -> pd.DataFrame:
        rows = []
        for group in table.groups:
            for item in table.replicates[group]:
                for value in item.values:
                    rows.append({"Group": group, "Value": value})
                rows.append({"Group": group, "Value": item.aggregate(
                    self.config.preset_tech_aggregate
                )})
        return pd.DataFrame(rows)

    def _superplot(self, ax: Axes, df_wide: pd.DataFrame, table: Any) -> None:
        cfg, look = self.config, self.look
        groups = list(table.groups)
        rng = np.random.default_rng(42)
        markers = ("o", "s", "^", "D", "v", "P", "X", "*")
        bio_palette = list(cfg.palette) or ["#3A6FB0"]
        # Same biological replicate ID keeps colour and shape across groups.
        bio_ids: list[str] = []
        for group in groups:
            for item in table.replicates[group]:
                if item.bio_id not in bio_ids:
                    bio_ids.append(item.bio_id)
        style = {
            bio: (bio_palette[i % len(bio_palette)], markers[i % len(markers)])
            for i, bio in enumerate(bio_ids)
        }
        x_positions = np.arange(len(groups), dtype=float)
        means = [float(df_wide[g].mean()) for g in groups]
        errors = [self._error_value(cast(pd.Series, df_wide[g]).dropna()) for g in groups]
        if cfg.preset_superplot_bars:
            ax.bar(
                x_positions,
                means,
                color=cfg.palette[: len(groups)],
                edgecolor=look.edge_color,
                linewidth=look.edge_width,
                alpha=look.fill_alpha,
                zorder=1,
            )
        ax.errorbar(
            x_positions,
            means,
            yerr=errors,
            fmt="none",
            ecolor=look.bar_error_color if cfg.preset_superplot_bars else look.error_color,
            elinewidth=look.error_width,
            capsize=look.cap_size,
            capthick=look.error_width,
            zorder=4,
        )
        small = max(cfg.point_size * 0.55, 2.0)
        large = cfg.point_size * 1.7
        for gi, group in enumerate(groups):
            items = table.replicates[group]
            n_bio = len(items)
            span = 0.28 if n_bio > 1 else 0.0
            offsets = (
                np.linspace(-span, span, n_bio) if n_bio > 1 else np.array([0.0])
            )
            for item, offset in zip(items, offsets):
                color, marker = style[item.bio_id]
                x0 = gi + float(offset)
                values = np.asarray(item.values, dtype=float)
                jitter = rng.uniform(-0.04, 0.04, size=len(values))
                if cfg.show_points:
                    ax.scatter(
                        np.full(len(values), x0) + jitter,
                        values,
                        s=small ** 2,
                        c=color,
                        marker=marker,
                        alpha=cfg.point_alpha,
                        linewidths=0.4,
                        edgecolors=color,
                        zorder=5,
                    )
                    ax.scatter(
                        [x0],
                        [item.aggregate(cfg.preset_tech_aggregate)],
                        s=large ** 2,
                        c=color,
                        marker=marker,
                        alpha=0.95,
                        linewidths=0.8,
                        edgecolors=look.edge_color,
                        zorder=6,
                    )
        ax.set_xticks(x_positions)
        ax.set_xticklabels(groups)

    def _strip_points(self, ax: Axes, long_df: pd.DataFrame, groups: list[str]) -> None:
        cfg = self.config
        sns.stripplot(
            data=long_df,
            x="Group",
            y="Value",
            order=groups,
            color=self.look.point_color,
            size=cfg.point_size,
            alpha=cfg.point_alpha,
            jitter=True,
            ax=ax,
        )

    def _qpcr_bars(
        self,
        ax: Axes,
        df_wide: pd.DataFrame,
        groups: list[str],
    ) -> None:
        """qPCR bars: geometric mean with asymmetric error bars.

        Statistics run on the log2 fold-change (−ΔΔCt) space, so the
        displayed central tendency and error bars are derived there and
        rotated back to the fold-change axis: bar height = 2^(mean log2FC),
        error-bar endpoints = 2^(mean log2FC ± err) — visually asymmetric
        on the linear fold-change axis, consistent with the tested space.
        """
        cfg, look = self.config, self.look
        x_positions = np.arange(len(groups))
        geo_means: list[float] = []
        lower_errs: list[float] = []
        upper_errs: list[float] = []
        for group in groups:
            geo, lower, upper = self._qpcr_geo_stats(cast(Any, df_wide[group]))
            geo_means.append(geo)
            lower_errs.append(lower)
            upper_errs.append(upper)

        ax.bar(
            x_positions,
            geo_means,
            color=cfg.palette[: len(groups)],
            edgecolor=look.edge_color,
            linewidth=look.edge_width,
            alpha=look.fill_alpha,
        )
        ax.errorbar(
            x_positions,
            geo_means,
            yerr=[lower_errs, upper_errs],
            fmt="none",
            ecolor=look.error_color,
            elinewidth=look.error_width,
            capsize=look.cap_size,
            capthick=look.error_width,
            zorder=6,
        )
        ax.set_xticks(x_positions)
        ax.set_xticklabels(groups)

    def _violin(
        self,
        ax: Axes,
        long_df: pd.DataFrame,
        df_wide: pd.DataFrame,
    ) -> None:
        cfg, look = self.config, self.look
        groups = list(df_wide.columns)

        sns.violinplot(
            data=long_df,
            x="Group",
            y="Value",
            hue="Group",
            order=groups,
            hue_order=groups,
            palette=cfg.palette[: len(groups)],
            saturation=look.fill_saturation,
            inner="quartile",
            linewidth=look.edge_width,
            ax=ax,
            legend=False,
        )

        if cfg.show_points:
            self._strip_points(ax, long_df, groups)

    def _line(
        self,
        ax: Axes,
        long_df: pd.DataFrame,
        df_wide: pd.DataFrame,
    ) -> None:
        cfg = self.config
        groups = list(df_wide.columns)
        x_positions = np.arange(len(groups))

        means = [df_wide[g].mean() for g in groups]
        errors = [self._error_value(cast(pd.Series, df_wide[g]).dropna()) for g in groups]

        if self._qpcr_log_display():
            geo_means, lower_err, upper_err = [], [], []
            for group in groups:
                geo, lower, upper = self._qpcr_geo_stats(cast(pd.Series, df_wide[group]))
                geo_means.append(geo)
                lower_err.append(lower)
                upper_err.append(upper)
            means, errors = geo_means, [lower_err, upper_err]

        look = self.look
        ax.errorbar(
            x_positions,
            means,
            yerr=errors,
            fmt="-o",
            color=cfg.palette[0],
            capsize=look.cap_size,
            capthick=look.mean_cap_width,
            linewidth=look.line_width,
            markersize=look.mean_marker_size,
        )

        if cfg.show_points:
            for i, g in enumerate(groups):
                vals = df_wide[g].dropna().to_numpy()
                jitter = np.random.default_rng(42).uniform(-0.05, 0.05, size=len(vals))
                ax.scatter(
                    np.full_like(vals, i, dtype=float) + jitter,
                    vals,
                    color=look.point_color,
                    s=cfg.point_size**2,
                    alpha=cfg.point_alpha,
                    zorder=5,
                )

        ax.set_xticks(x_positions)
        ax.set_xticklabels(groups)

    # ------------------------------------------------------------------
    # From 1.6: a fixed plot area, every group in its own color
    # ------------------------------------------------------------------

    def _group_color(self, index: int) -> str:
        """Palette color of the group at *index*; the palette repeats.

        In a grouped chart the color follows the series, not the position.
        """
        palette = self.config.palette
        if self._slot_series is not None:
            index = self._slot_series[index] or 0
        return palette[index % len(palette)]

    def _is_gap(self, index: int) -> bool:
        """Whether position *index* is the space between two clusters."""
        return self._slot_series is not None and self._slot_series[index] is None

    def _single_color(self) -> str:
        """Line charts and dose curves: the palette's first color, not the control gray."""
        if self.look.mono:
            return self.look.mono_curve
        palette = self.config.palette
        if len(palette) > 1 and palette[0].upper() == CONTROL_GRAY:
            return palette[1]
        return palette[0]

    def _sized_figure(self, df_wide: pd.DataFrame, stats_result: StatsResult | None) -> Figure:
        """Grouped chart: each group gets a set width of a 48 mm tall plot."""
        cfg, look = self.config, self.look
        groups = list(df_wide.columns)
        n = len(groups)
        values = [df_wide[g].dropna().to_numpy(dtype=float) for g in groups]
        chart = cfg.chart_type
        draw = {
            ChartType.BAR_SCATTER: self._bars_sized,
            ChartType.VIOLIN: self._violins_sized,
            ChartType.BOX: self._boxes_sized,
            ChartType.LINE: self._line_sized,
        }[chart]

        with style_for(cfg):
            labels, group_width = self._group_labels(groups, look.group_width[chart])
            width = n * group_width
            fig, ax = new_figure((width + 2.0, look.plot_height + 2.0))
            place_plot(fig, ax, width, look.plot_height, 1.0, 1.0)
            ax.set_xlim(-0.5 - look.x_pad, n - 0.5 + look.x_pad)
            tops, lows = draw(ax, values)
            shown = self._shown_points(values, chart)
            for i, points in enumerate(shown):
                if points.size:
                    tops[i] = max(tops[i], float(points.max()))
                    lows[i] = min(lows[i], float(points.min()))
            ax.set_xticks(np.arange(n), labels)
            ax.tick_params(axis="x", length=0, pad=look.group_name_pad)
            ax.set_xlabel(cfg.x_label)
            ax.set_ylabel(cfg.y_label)
            if cfg.title:
                ax.set_title(cfg.title)
            data_per_pt = self._fit_y_sized(ax, groups, tops, lows, stats_result, width)
            paired = self._paired_rows(df_wide)
            if paired is not None:
                self._paired_lines(ax, paired)
            self._swarm_sized(ax, shown, chart, data_per_pt, width, centered=paired is not None)
            fit_canvas_to_plot(fig, ax, width, look.plot_height, look.canvas_pad)
        return fig

    def _grouped_figure(self, table: pd.DataFrame, stats_result: StatsResult | None) -> Figure:
        """Clusters of series: bars side by side, colored by series (from 1.8).

        *table* has the label column first (see ``two_way.grouped_frame``).
        Positions are whole numbers with one left empty between clusters,
        so the marks are placed as for groups.
        """
        from dataclasses import replace

        from matplotlib.patches import Patch

        from .two_way import cluster_frames

        cfg = self.config
        chart = cfg.chart_type
        if chart not in _GROUPED_SLOT_WIDTH:
            raise ValueError(
                "A grouped chart is drawn as bars, boxes or violins; choose one of "
                "these chart types."
            )
        if not self.look.sized_plot:
            raise ValueError("Grouped charts need the figure look of 1.6 or later.")
        frames = cluster_frames(table)
        series = [str(c) for c in table.columns[1:]]
        pitch = len(series) + 1
        n = len(frames) * pitch - 1
        values: list[np.ndarray] = [np.empty(0) for _ in range(n)]
        slot_series: list[int | None] = [None] * n
        for i, (_name, frame) in enumerate(frames):
            for j, name in enumerate(series):
                values[i * pitch + j] = frame[name].dropna().to_numpy(dtype=float)
                slot_series[i * pitch + j] = j
        centers = [i * pitch + (len(series) - 1) / 2 for i in range(len(frames))]

        base_look = self.look
        # Bars of a cluster stand close together.
        self.look = look = replace(base_look, bar_width=0.8, box_width=0.72)
        self._slot_series = slot_series
        draw = {
            ChartType.BAR_SCATTER: self._bars_sized,
            ChartType.VIOLIN: self._violins_sized,
            ChartType.BOX: self._boxes_sized,
        }[chart]
        try:
            with style_for(cfg):
                labels, slot_width = self._cluster_labels(
                    [name for name, _ in frames], len(series), n, _GROUPED_SLOT_WIDTH[chart]
                )
                width = n * slot_width
                fig, ax = new_figure((width + 2.0, look.plot_height + 2.0))
                place_plot(fig, ax, width, look.plot_height, 1.0, 1.0)
                ax.set_xlim(-0.5 - look.x_pad, n - 0.5 + look.x_pad)
                tops, lows = draw(ax, values)
                shown = self._shown_points(values, chart)
                for i, points in enumerate(shown):
                    if points.size:
                        tops[i] = max(tops[i], float(points.max()))
                        lows[i] = min(lows[i], float(points.min()))
                for i in range(n):
                    if slot_series[i] is None:
                        tops[i], lows[i] = -np.inf, np.inf
                ax.set_xticks(centers, labels)
                ax.tick_params(axis="x", length=0, pad=look.group_name_pad)
                ax.set_xlabel(cfg.x_label)
                ax.set_ylabel(cfg.y_label)
                if cfg.title:
                    ax.set_title(cfg.title)
                marks = self._grouped_marks(frames, series, pitch, stats_result)
                data_per_pt = self._fit_y_sized(
                    ax, [str(i) for i in range(n)], tops, lows, None, width, marks=marks
                )
                self._swarm_sized(ax, shown, chart, data_per_pt, width)
                ax.legend(
                    handles=[
                        Patch(
                            facecolor=look.face(self.config.palette[j % len(self.config.palette)]),
                            edgecolor=look.edge(self.config.palette[j % len(self.config.palette)]),
                            linewidth=look.group_edge_width, label=name,
                        )
                        for j, name in enumerate(series)
                    ],
                    loc="upper left", borderaxespad=0.0,
                    bbox_to_anchor=(1.0 + 8.0 / (width * 72), 1.0),
                    frameon=False, fontsize=look.legend_font_size,
                    handlelength=1.0, handleheight=1.0, handletextpad=0.5,
                    labelspacing=0.35, borderpad=0.0,
                )
                fit_canvas_to_plot(fig, ax, width, look.plot_height, look.canvas_pad)
        finally:
            self.look = base_look
            self._slot_series = None
        return fig

    def _cluster_labels(
        self, clusters: list[str], n_series: int, n: int, slot_width: float
    ) -> tuple[list[str], float]:
        """Cluster names wrapped to their cluster; wider positions if a word cannot fit."""
        look = self.look
        size = FontProperties(size=matplotlib.rcParams["xtick.labelsize"]).get_size_in_points()
        share = n / (n + 2 * look.x_pad)
        # A name may reach half way into the space beside its cluster.
        reach = n_series + 0.5
        room = slot_width * 72 * share * reach - 2.0
        labels = [wrap_label(str(c), room, size) for c in clusters]
        widest = max(
            (text_width_pt(line, size) for label in labels for line in label.split("\n")),
            default=0.0,
        )
        if widest > room:
            slot_width = (widest + 2.0) / 72 / share / reach
        return labels, slot_width

    def _grouped_marks(
        self,
        frames: list[tuple[str, pd.DataFrame]],
        series: list[str],
        pitch: int,
        stats_result: StatsResult | None,
    ) -> list[ann.GroupBracket]:
        """Letters or brackets within each cluster, and the letters over clusters."""
        grouped = getattr(stats_result, "grouped", None)
        if grouped is None:
            return []
        cfg, look = self.config, self.look
        marks: list[ann.GroupBracket] = []
        for i, (name, _frame) in enumerate(frames):
            positions = {s: i * pitch + j for j, s in enumerate(series)}
            cluster = grouped.cluster(name)
            if cfg.annotation_format is AnnotationFormat.LETTERS and cluster.letters:
                marks.extend(ann.letter_marks(
                    {positions[s]: cluster.letters.get(s, "") for s in series}, look
                ))
            else:
                marks.extend(ann.plan_pairs(
                    positions, ann.shown_pairs(cluster.pairs, cfg), cfg, look
                ))
        if cfg.cluster_letters and grouped.between_letters:
            for i, (name, _frame) in enumerate(frames):
                text = grouped.between_letters.get(name, "")
                if text:
                    marks.append(ann.cluster_mark(
                        i * pitch, i * pitch + len(series) - 1, text, look
                    ))
        return marks

    def _group_labels(self, groups: list[str], group_width: float) -> tuple[list[str], float]:
        """Group names broken onto lines to fit their width; wider if a word cannot."""
        look = self.look
        n = len(groups)
        size = FontProperties(size=matplotlib.rcParams["xtick.labelsize"]).get_size_in_points()
        spacing_pt = group_width * 72 * n / (n + 2 * look.x_pad)
        room = spacing_pt - 2.0
        labels = [wrap_label(str(g), room, size) for g in groups]
        widest = max(
            (text_width_pt(line, size) for label in labels for line in label.split("\n")),
            default=0.0,
        )
        if widest > room:
            group_width = (widest + 2.0) / 72 * (n + 2 * look.x_pad) / n
        return labels, group_width

    def _shown_points(self, values: list[np.ndarray], chart: ChartType) -> list[np.ndarray]:
        """Raw values drawn as points: all of them, or a box plot's outliers."""
        if self.config.show_points:
            return values
        if chart is ChartType.BOX:
            return [
                np.asarray(boxplot_stats(v)[0]["fliers"], dtype=float) if v.size else v
                for v in values
            ]
        return [v[:0] for v in values]

    def _fit_y_sized(
        self,
        ax: Axes,
        groups: list[str],
        tops: list[float],
        lows: list[float],
        stats_result: StatsResult | None,
        width: float,
        marks: list[ann.GroupBracket] | None = None,
    ) -> float:
        """Round y-axis and brackets; returns data units per point.

        *marks*: brackets and letters already planned (a grouped chart),
        instead of those of *stats_result*.

        The axis ends on the first round tick above the data. It grows by
        whole ticks for brackets while the data keeps ``min_data_share``
        of it; brackets that still do not fit sit above it. In a frame it
        grows until they fit.
        """
        cfg, look = self.config, self.look
        n = len(groups)
        height_pt = look.plot_height * 72
        x_per_pt = (n + 2 * look.x_pad) / (width * 72)
        data_top, data_low = max(tops), min(lows)
        bottom, top, step = nice_axis(data_low, data_top + 0.02 * (data_top - data_low))
        if marks is not None:
            brackets = marks
        elif ann.uses_letters(stats_result, cfg):
            brackets = ann.plan_letters(groups, cast(StatsResult, stats_result), look)
        elif stats_result is not None:
            brackets = ann.plan_over_groups(groups, stats_result, cfg, look)
        else:
            brackets = []

        def place(top: float) -> float:
            return ann.stack_over_groups(
                brackets, tops, (top - bottom) / height_pt, x_per_pt, look
            )

        needed = place(top) if brackets else data_top
        # Inside a frame brackets cannot sit above the axis: it always grows.
        while needed > top and (
            cfg.frame or (data_top - bottom) / (top + step - bottom) >= look.min_data_share
        ):
            top += step
            needed = place(top)
        ax.set_ylim(bottom, top)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        data_per_pt = (top - bottom) / height_pt
        if brackets:
            ann.draw_over_groups(ax, brackets, data_per_pt, look, feet=cfg.bracket_feet)
            if ax.get_title() and needed > top:
                # Brackets above the axis: the title goes over them.
                ax.set_title(ax.get_title(), y=1.0 + (needed - top) / (top - bottom))
        return data_per_pt

    def _error_bars_sized(
        self, values: list[np.ndarray]
    ) -> tuple[list[float], list[float], list[float]]:
        """(centers, lower, upper) per group: means, or qPCR geometric means."""
        if self._qpcr_log_display():
            stats = [self._qpcr_geo_stats(pd.Series(v, dtype=float)) for v in values]
            return [s[0] for s in stats], [s[1] for s in stats], [s[2] for s in stats]
        centers = [float(np.mean(v)) if v.size else 0.0 for v in values]
        errors = [self._error_value(pd.Series(v, dtype=float)) for v in values]
        return centers, errors, errors

    def _bars_sized(self, ax: Axes, values: list[np.ndarray]) -> tuple[list[float], list[float]]:
        look = self.look
        centers, lower, upper = self._error_bars_sized(values)
        tops, lows = [], []
        for i, (height, down, up) in enumerate(zip(centers, lower, upper, strict=True)):
            if self._is_gap(i):
                tops.append(0.0)
                lows.append(0.0)
                continue
            color = self._group_color(i)
            ax.bar(
                i, height, width=look.bar_width, facecolor=look.face(color),
                edgecolor=look.edge(color), linewidth=look.group_edge_width, zorder=1,
            )
            if down or up:
                ax.errorbar(
                    i, height, yerr=[[down], [up]], fmt="none",
                    ecolor=look.stroke(color),
                    elinewidth=look.group_edge_width, capsize=look.group_cap_size,
                    capthick=look.group_edge_width, zorder=3.5,  # over the points
                )
            tops.append(max(height + up, 0.0))
            lows.append(min(height - down, 0.0))
        return tops, lows

    def _violins_sized(
        self, ax: Axes, values: list[np.ndarray]
    ) -> tuple[list[float], list[float]]:
        """Pointed violins with a solid median and dashed quartiles.

        Each is 0.8 of the group spacing at its widest.
        """
        look = self.look
        densities = [violin_density(v) for v in values]
        half = 0.4
        tops, lows = [], []
        for i, (group, density) in enumerate(zip(values, densities, strict=True)):
            color = self._group_color(i)
            if not group.size:
                tops.append(0.0)
                lows.append(0.0)
                continue
            if density is None:
                ax.plot(
                    [i - half / 2, i + half / 2], [float(group.mean())] * 2,
                    color=look.edge(color), linewidth=look.group_edge_width, zorder=1,
                )
                tops.append(float(group.max()))
                lows.append(min(float(group.min()), 0.0))
                continue
            support, height = density
            span = height / height.max() * half
            ax.fill_betweenx(
                support, i - span, i + span, facecolor=look.face(color),
                edgecolor=look.edge(color), linewidth=look.group_edge_width, zorder=1,
            )
            inner = look.stroke(color)
            q1, median, q3 = np.percentile(group, [25, 50, 75])
            for value, line_width, dashed in (
                (q1, look.quartile_line_width, True),
                (median, look.median_line_width, False),
                (q3, look.quartile_line_width, True),
            ):
                reach = float(np.interp(value, support, span))
                ax.plot(
                    [i - reach, i + reach], [value, value], color=inner,
                    linewidth=line_width, solid_capstyle="butt", dash_capstyle="butt",
                    linestyle=(0, look.quartile_dashes) if dashed else "-", zorder=4,
                )
            tops.append(float(support.max()))
            lows.append(min(float(support.min()), 0.0))
        return tops, lows

    def _boxes_sized(self, ax: Axes, values: list[np.ndarray]) -> tuple[list[float], list[float]]:
        """Box from the quartiles, whiskers to 1.5 IQR, median in the darker shade."""
        look = self.look
        half = look.box_width / 2
        tops, lows = [], []
        for i, group in enumerate(values):
            color = self._group_color(i)
            if not group.size:
                tops.append(0.0)
                lows.append(0.0)
                continue
            box = boxplot_stats(group)[0]
            ax.add_patch(Rectangle(
                (i - half, box["q1"]), 2 * half, box["q3"] - box["q1"],
                facecolor=look.face(color), edgecolor=look.edge(color),
                linewidth=look.group_edge_width, zorder=1,
            ))
            line = {"color": look.edge(color), "linewidth": look.group_edge_width,
                    "solid_capstyle": "butt", "zorder": 1}
            ax.plot([i, i], [box["whislo"], box["q1"]], **line)
            ax.plot([i, i], [box["q3"], box["whishi"]], **line)
            cap = look.whisker_cap / 2
            for end in (box["whislo"], box["whishi"]):
                ax.plot([i - cap, i + cap], [end, end], **line)
            ax.plot(
                [i - half, i + half], [box["med"]] * 2,
                color=look.stroke(color),
                linewidth=look.median_line_width, solid_capstyle="butt", zorder=4,
            )
            tops.append(float(max(box["whishi"], box["q3"])))
            lows.append(min(float(box["whislo"]), 0.0))
        return tops, lows

    def _line_sized(self, ax: Axes, values: list[np.ndarray]) -> tuple[list[float], list[float]]:
        """Means joined by a line; solid means ringed in the background color."""
        look = self.look
        color = self._single_color()
        centers, lower, upper = self._error_bars_sized(values)
        x = np.arange(len(values))
        ax.plot(x, centers, color=color, linewidth=look.line_width, zorder=3)
        # The error bars are drawn over the means, a shade darker.
        ax.errorbar(
            x, centers, yerr=[lower, upper], fmt="o",
            ecolor=look.dark(color),
            elinewidth=look.group_edge_width, capsize=look.group_cap_size,
            capthick=look.group_edge_width, markersize=look.mean_marker_size,
            markerfacecolor=color, markeredgecolor=matplotlib.rcParams["axes.facecolor"],
            markeredgewidth=look.mean_ring_width, barsabove=True, zorder=3.5,
        )
        tops = [c + u for c, u in zip(centers, upper, strict=True)]
        lows = [min(c - d, 0.0) for c, d in zip(centers, lower, strict=True)]
        return tops, lows

    def _paired_rows(self, df_wide: pd.DataFrame) -> np.ndarray | None:
        """Paired analysis: the rows with a value in every group, else None."""
        if not self.config.paired or df_wide.shape[1] < 2:
            return None
        rows = df_wide.apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=float)
        return rows if len(rows) else None

    def _paired_lines(self, ax: Axes, rows: np.ndarray) -> None:
        """One gray line per subject through its values, under the points."""
        look = self.look
        x = np.arange(rows.shape[1])
        for row in rows:
            ax.plot(
                x, row, color="#9a9a9a", linewidth=look.group_edge_width * 0.75,
                zorder=2.5, clip_on=False, solid_capstyle="round",
            )

    def _swarm_sized(
        self, ax: Axes, shown: list[np.ndarray], chart: ChartType, data_per_pt: float,
        width: float, centered: bool = False,
    ) -> None:
        """Hollow points in a beeswarm around each group's center.

        *centered*: paired points sit on the group center, where the lines
        joining each subject's values meet them.
        """
        look = self.look
        n = len(shown)
        size, edge = look.point_sizes[chart]
        pt_per_group = width * 72 / (n + 2 * look.x_pad)
        face = matplotlib.rcParams["axes.facecolor"]
        for i, points in enumerate(shown):
            if not points.size:
                continue
            if chart is ChartType.LINE:
                outline = look.tint(self._single_color(), look.raw_share)
                zorder = 2.0
            else:
                outline = look.point_edge(self._group_color(i))
                zorder = 3.0
            offsets = (
                np.zeros(points.size) if centered
                else beeswarm(points / data_per_pt, size + edge, look.swarm_gap)
            )
            ax.scatter(
                i + np.clip(offsets / pt_per_group, -0.4, 0.4), points,
                s=size**2, facecolors=face, edgecolors=[outline], linewidths=edge,
                zorder=zorder, clip_on=False,
            )

    # ------------------------------------------------------------------
    # Dose-response (IC50)
    # ------------------------------------------------------------------

    def _dose_response_figure(self, df_wide: pd.DataFrame) -> Figure:
        """Generate a dose-response curve, with IC50 markers when requested."""
        cfg = self.config
        fit_info = cast(Any, cfg.ic50_fit_info)
        conc = np.array(fit_info.concentrations, dtype=float)
        dose_cols = fit_info.dose_col_names
        params = fit_info.fit_params
        method = params.get("method", "four_pl")
        # Older figures stored the curve midpoint under "ic50".
        midpoint = params.get("midpoint", params.get("ic50"))
        # The fit is on the viability scale; inhibition is its mirror image.
        inhibition = fit_info.readout == "inhibition"
        look = self.look
        if look.sized_plot:
            return self._dose_curve_sized(df_wide)

        with style_for(cfg):
            fig, ax = new_figure(self._resolve_figsize())

            # Decide x-axis scale: auto-detect or user override
            scale = cfg.preset_dose_axis_scale
            if scale == DoseAxisScale.AUTO:
                use_log = (conc.max() / conc.min()) > 100
            else:
                use_log = scale == DoseAxisScale.LOG

            means = np.array([df_wide[col].dropna().mean() for col in dose_cols])
            if fit_info.style == 1:
                self._dose_points_classic(ax, df_wide, conc, means, dose_cols)
            else:
                self._dose_points(ax, df_wide, conc, means, dose_cols, use_log)

            # Draw fit curve based on method
            if method == "three_pl":
                from .presets.cck8 import _three_param_logistic

                if use_log:
                    x_fit = np.geomspace(conc.min() * 0.5, conc.max() * 2, 200)
                else:
                    margin = (conc.max() - conc.min()) * 0.1
                    x_fit = np.linspace(conc.min() - margin, conc.max() + margin, 200)
                    x_fit = x_fit[x_fit > 0]
                y_fit = _three_param_logistic(
                    x_fit,
                    params["bottom"],
                    midpoint,
                    params["hill"],
                )
                if inhibition:
                    y_fit = 100.0 - y_fit
                ax.plot(
                    x_fit,
                    y_fit,
                    "-",
                    color=cfg.palette[0],
                    linewidth=look.line_width,
                    label="3PL fit",
                    zorder=4,
                )
            elif method == "log_linear":
                # Connect mean points with lines instead of a smooth curve
                sort_idx = np.argsort(conc)
                ax.plot(
                    conc[sort_idx],
                    means[sort_idx],
                    "-",
                    color=cfg.palette[0],
                    linewidth=look.line_width,
                    label="Interpolation",
                    zorder=4,
                )
            else:
                # Legacy 4PL
                from .tools.standard_curve import (
                    four_param_logistic as _four_param_logistic,
                )

                if use_log:
                    x_fit = np.geomspace(conc.min() * 0.5, conc.max() * 2, 200)
                else:
                    margin = (conc.max() - conc.min()) * 0.1
                    x_fit = np.linspace(conc.min() - margin, conc.max() + margin, 200)
                    x_fit = x_fit[x_fit > 0]
                y_fit = _four_param_logistic(
                    x_fit,
                    params["bottom"],
                    params["top"],
                    params["ic50"],
                    params["hill"],
                )
                ax.plot(
                    x_fit,
                    y_fit,
                    "-",
                    color=cfg.palette[0],
                    linewidth=look.line_width,
                    label="4PL fit",
                    zorder=4,
                )

            if fit_info.show_ic50:
                self._mark_ic50(ax, fit_info, look)
            if fit_info.style > 1 and cfg.preset_dose_box:
                # A corner the curve does not pass through.
                ax.legend(
                    loc="upper left" if inhibition else "lower left",
                    frameon=True, framealpha=look.legend_frame_alpha, edgecolor="none",
                    fontsize=look.legend_font_size,
                )

            if use_log:
                ax.set_xscale("log")
            unit = f" ({fit_info.unit})" if fit_info.unit else ""
            ax.set_xlabel(cfg.x_label or f"Concentration{unit}")
            ax.set_ylabel(cfg.y_label)
            if cfg.title:
                ax.set_title(cfg.title)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=False))
            fit_canvas(fig, ax, cfg)

        return fig

    def _dose_curve_sized(self, df_wide: pd.DataFrame) -> Figure:
        """Dose curve in the palette's first color, wells as hollow points."""
        cfg, look = self.config, self.look
        fit_info = cast(Any, cfg.ic50_fit_info)
        conc = np.array(fit_info.concentrations, dtype=float)
        dose_cols = fit_info.dose_col_names
        values = [df_wide[c].dropna().to_numpy(dtype=float) for c in dose_cols]
        means = np.array([float(v.mean()) if v.size else np.nan for v in values])
        errors = self._dose_errors(df_wide, dose_cols)
        color = self._single_color()
        width = look.curve_plot_width
        scale = cfg.preset_dose_axis_scale
        if scale == DoseAxisScale.AUTO:
            use_log = bool(conc.min() > 0 and conc.max() / conc.min() > 100)
        else:
            use_log = scale == DoseAxisScale.LOG

        with style_for(cfg):
            fig, ax = new_figure((width + 2.0, look.plot_height + 2.0))
            place_plot(fig, ax, width, look.plot_height, 1.0, 1.0)
            # Positions in axis units: log10 of the dose on a log axis.
            centers = np.log10(conc) if use_log else conc.copy()
            span = float(np.ptp(centers)) or 1.0
            limits = (centers.min() - look.dose_pad * span, centers.max() + look.dose_pad * span)

            def to_x(units: Any) -> Any:
                return 10.0 ** np.asarray(units) if use_log else np.asarray(units)

            xlim = (float(to_x(limits[0])), float(to_x(limits[1])))
            if use_log:
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlim(xlim)

            everything = np.concatenate([*values, means + errors, means - errors])
            everything = everything[np.isfinite(everything)]
            low = float(everything.min()) if everything.size else 0.0
            high = float(everything.max()) if everything.size else 100.0
            if low >= -5 and high <= 110:
                ylim, step = (-5.0, 115.0), 25.0
            else:
                bottom, top, step = nice_axis(low, high + 0.1 * (high - low))
                ylim = (bottom - 0.04 * (top - bottom), top)
            ax.set_ylim(ylim)
            ax.yaxis.set_major_locator(MultipleLocator(step))

            half = 0.3 * float(np.diff(np.sort(centers)).min()) if len(centers) > 1 else 0.3
            if not use_log:
                half = min(half, 0.8 * float(conc.min()))  # boxes stay right of zero
            if cfg.preset_dose_box:
                self._dose_boxes_sized(ax, values, centers, half, color, to_x)
            curve_x, curve_y, curve_label = self._dose_curve_points(
                fit_info, conc, means, xlim, use_log
            )
            ax.plot(curve_x, curve_y, "-", color=color, linewidth=look.line_width,
                    label=curve_label, zorder=3)
            ax.errorbar(
                conc, means, yerr=None if cfg.preset_dose_box else errors, fmt="none",
                ecolor=look.dark(color),
                elinewidth=look.group_edge_width, capsize=look.group_cap_size,
                capthick=look.group_edge_width, zorder=4.5,  # over the means
            )
            ax.plot(
                conc, means, linestyle="none", marker="o", markersize=look.mean_marker_size,
                markerfacecolor=color, markeredgecolor=matplotlib.rcParams["axes.facecolor"],
                markeredgewidth=look.mean_ring_width, zorder=4, label="Mean",
            )
            size, edge = look.point_sizes[ChartType.LINE]
            pt_per_unit = width * 72 / (limits[1] - limits[0])
            shown = values if cfg.show_points else [
                np.asarray(boxplot_stats(v)[0]["fliers"], dtype=float)
                if cfg.preset_dose_box and v.size else v[:0]
                for v in values
            ]
            outline = look.tint(color, look.raw_share)
            for center, wells in zip(centers, shown, strict=True):
                if not wells.size:
                    continue
                # Wells side by side in their order on the sheet.
                spread = look.well_spread * (wells.size > 1)
                offsets = np.linspace(-spread, spread, wells.size) / pt_per_unit
                offsets = np.clip(offsets, -half, half)
                ax.scatter(
                    to_x(center + offsets), wells, s=size**2,
                    facecolors=matplotlib.rcParams["axes.facecolor"], edgecolors=[outline],
                    linewidths=edge, zorder=2,
                )
            if fit_info.show_ic50:
                self._mark_ic50_sized(ax, fit_info, xlim[0], ylim[0])
            if cfg.preset_dose_box:
                ax.legend(
                    loc="upper left" if fit_info.readout == "inhibition" else "lower left",
                    frameon=True, framealpha=look.legend_frame_alpha, edgecolor="none",
                    fontsize=look.legend_font_size,
                )
            unit = f" ({fit_info.unit})" if fit_info.unit else ""
            ax.set_xlabel(cfg.x_label or f"Concentration{unit}")
            ax.set_ylabel(cfg.y_label)
            if cfg.title:
                ax.set_title(cfg.title)
            fit_canvas_to_plot(fig, ax, width, look.plot_height, look.canvas_pad)
        return fig

    def _dose_boxes_sized(
        self, ax: Axes, values: list[np.ndarray], centers: np.ndarray, half: float,
        color: str, to_x: Any,
    ) -> None:
        look = self.look
        for i, (center, wells) in enumerate(zip(centers, values, strict=True)):
            if not wells.size:
                continue
            box = boxplot_stats(wells)[0]
            left, right = to_x([center - half * 0.6, center + half * 0.6])
            ax.fill_between(
                [left, right], box["q1"], box["q3"], facecolor=look.face(color),
                edgecolor=look.edge(color), linewidth=look.group_edge_width, zorder=1,
                label="Median, IQR" if i == 0 else None,
            )
            ax.plot([left, right], [box["med"]] * 2, color=look.stroke(color),
                    linewidth=look.median_line_width, solid_capstyle="butt", zorder=3)
            x = float(to_x(center))
            ax.vlines([x, x], [box["whislo"], box["q3"]], [box["q1"], box["whishi"]],
                      color=look.edge(color), linewidth=look.group_edge_width, zorder=1)

    @staticmethod
    def _dose_curve_points(
        fit_info: Any, conc: np.ndarray, means: np.ndarray, xlim: tuple[float, float],
        use_log: bool,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """The fitted curve across the whole dose axis, or means joined up."""
        params = fit_info.fit_params
        method = params.get("method", "four_pl")
        if method == "log_linear":
            order = np.argsort(conc)
            return conc[order], means[order], "Interpolation"
        if use_log:
            x = np.geomspace(xlim[0], xlim[1], 300)
        else:
            x = np.linspace(max(xlim[0], 1e-12), xlim[1], 300)
        if method == "three_pl":
            from .presets.cck8 import _three_param_logistic

            midpoint = params.get("midpoint", params.get("ic50"))
            y = _three_param_logistic(x, params["bottom"], midpoint, params["hill"])
            if fit_info.readout == "inhibition":
                y = 100.0 - y
            return x, y, "3PL fit"
        from .tools.standard_curve import four_param_logistic

        y = four_param_logistic(x, params["bottom"], params["top"], params["ic50"], params["hill"])
        return x, y, "4PL fit"

    def _mark_ic50_sized(self, ax: Axes, fit_info: Any, x_start: float, y_start: float) -> None:
        """Dashed lines from the axes to the curve at 50 %, value in the corner."""
        look = self.look
        unit = f" {fit_info.unit}" if fit_info.unit else ""
        ic50 = fit_info.fit_params.get("ic50")
        name = r"IC$_\mathregular{50}$"
        if ic50 is None:
            if not fit_info.ic50_text:
                return
            sign, value = fit_info.ic50_text[0], fit_info.ic50_text[1:]
            note = f"{name} {sign} {value}{unit}"
        else:
            line = {
                "color": look.reference_color, "alpha": look.reference_alpha,
                "linewidth": look.reference_width, "zorder": 1.5,
                "linestyle": (0, look.reference_dashes) if look.reference_dashes else "--",
            }
            ax.plot([x_start, ic50], [50, 50], **line)
            ax.plot([ic50, ic50], [y_start, 50], **line)
            note = f"{name} = {ic50:.3g}{unit}"
        ax.annotate(
            note, xy=(1, 1), xycoords="axes fraction",
            xytext=(-look.note_offset[0], -look.note_offset[1]), textcoords="offset points",
            ha="right", va="top", fontsize=look.note_font_size, zorder=7,
        )

    def _dose_errors(self, df_wide: pd.DataFrame, dose_cols: list[str]) -> np.ndarray:
        return np.array(
            [self._error_value(cast(pd.Series, df_wide[col]).dropna()) for col in dose_cols]
        )

    def _dose_points_classic(
        self,
        ax: Axes,
        df_wide: pd.DataFrame,
        conc: np.ndarray,
        means: np.ndarray,
        dose_cols: list[str],
    ) -> None:
        """Points as drawn before 1.4, so saved figures rebuild unchanged."""
        cfg, look = self.config, self.look
        for x, col in zip(conc, dose_cols, strict=True):
            vals = df_wide[col].dropna().to_numpy()
            ax.scatter(
                np.full_like(vals, x),
                vals,
                color=cfg.palette[0],
                s=cfg.point_size**2,
                alpha=cfg.point_alpha,
                zorder=5,
            )
        ax.errorbar(
            conc,
            means,
            yerr=self._dose_errors(df_wide, dose_cols),
            fmt="o",
            color=cfg.palette[0],
            capsize=look.cap_size,
            capthick=look.mean_cap_width,
            markersize=look.mean_marker_size,
            zorder=6,
            label="Mean",
        )

    def _dose_points(
        self,
        ax: Axes,
        df_wide: pd.DataFrame,
        conc: np.ndarray,
        means: np.ndarray,
        dose_cols: list[str],
        use_log: bool,
    ) -> None:
        """Hollow wells beside a solid mean, optionally over a box plot."""
        cfg, look = self.config, self.look
        color = cfg.palette[0]
        # Work in axis units so boxes and jitter look even on a log axis.
        centers = np.log10(conc) if use_log else conc
        half = min(
            0.3 * float(np.diff(np.sort(centers)).min()), 0.04 * float(np.ptp(centers))
        )
        if not use_log:
            half = min(half, 0.8 * float(conc.min()))  # stay above zero

        def to_x(values: Any) -> Any:
            return 10.0 ** np.asarray(values) if use_log else np.asarray(values)

        rng = np.random.default_rng(42)
        for i, (center, col) in enumerate(zip(centers, dose_cols, strict=True)):
            vals = df_wide[col].dropna().to_numpy()
            if cfg.preset_dose_box:
                box = boxplot_stats(vals)[0]
                left, right = to_x([center - half, center + half])
                ax.fill_between(
                    [left, right], box["q1"], box["q3"],
                    facecolor=to_rgba(color, look.box_fill_alpha), edgecolor=color,
                    linewidth=look.box_edge_width,
                    zorder=3, label="Median, IQR" if i == 0 else None,
                )
                ax.hlines(
                    box["med"], left, right, color=color, linewidth=look.median_width, zorder=4
                )
                ax.vlines(
                    [conc[i]] * 2, [box["whislo"], box["q3"]], [box["q1"], box["whishi"]],
                    color=color, linewidth=look.box_edge_width, zorder=3,
                )
            if cfg.show_points:
                shown = vals
            else:
                # A box plot always shows its outliers.
                shown = box["fliers"] if cfg.preset_dose_box else vals[:0]
            jitter = rng.uniform(-0.6, 0.6, size=len(shown)) * half
            ax.scatter(
                to_x(center + jitter),
                shown,
                facecolors="none",
                edgecolors=look.well_edge_color,
                linewidths=look.well_edge_width,
                s=cfg.point_size**2,
                alpha=cfg.point_alpha,
                zorder=5,
            )
        # The box already shows the spread.
        errors = None if cfg.preset_dose_box else self._dose_errors(df_wide, dose_cols)
        ax.errorbar(
            conc,
            means,
            yerr=errors,
            fmt="o",
            color=color,
            capsize=look.cap_size,
            capthick=look.mean_cap_width,
            markersize=look.mean_marker_size,
            zorder=6,
            label="Mean",
        )

    @staticmethod
    def _mark_ic50(ax: Axes, fit_info: Any, look: Look) -> None:
        """Mark the 50 % level and the IC50, or say that it was not reached."""
        line = {
            "linestyle": "--", "color": look.reference_color,
            "linewidth": look.reference_width, "zorder": 3,
        }
        ax.axhline(y=50, **line)
        unit = f" {fit_info.unit}" if fit_info.unit else ""
        ic50 = fit_info.fit_params.get("ic50")
        if ic50 is None:
            if fit_info.ic50_text:
                sign, value = fit_info.ic50_text[0], fit_info.ic50_text[1:]
                ax.text(
                    0.97, 0.97, f"IC50 {sign} {value}{unit}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=look.note_font_size, zorder=7,
                )
            return
        # Vertical dashed line at IC50
        ax.axvline(x=ic50, **line)
        # Label on the side the curve does not pass through.
        label_dy = -22 if fit_info.readout == "inhibition" else 15
        ax.annotate(
            f"IC50 = {ic50:.4g}{unit}",
            xy=(ic50, 50),
            xytext=(15, label_dy),
            textcoords="offset points",
            fontsize=look.note_font_size,
            arrowprops={"arrowstyle": "->", "color": look.reference_color},
            zorder=7,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_qpcr(self) -> bool:
        """Whether the current preset is the qPCR ΔΔCt transform."""
        return self.config.experiment_preset is ExperimentPreset.QPCR

    def _qpcr_log_display(self) -> bool:
        """Whether qPCR charts use log-space geometric-mean display.

        Linear space falls back to the standard arithmetic-mean chart paths
        with symmetric error bars; hypothesis tests always run in log2 space
        regardless of this display choice.
        """
        return (
            self._is_qpcr()
            and self.config.preset_qpcr_error_space is QPCRErrorSpace.LOG
        )

    def _qpcr_geo_stats(self, series: pd.Series) -> tuple[float, float, float]:
        """Geometric mean plus asymmetric error-bar offsets, in fold-change units.

        The error magnitude is computed on log2(fold change) (= −ΔΔCt) with
        the configured :class:`ErrorBarType`, then rotated back through the
        exponential so the bar/error display stays consistent with the space
        the statistics were computed on.
        """
        logs = np.log2(series.dropna().to_numpy(dtype=float))
        if logs.size == 0:
            return 0.0, 0.0, 0.0
        mean_log = float(np.mean(logs))
        err_log = self._log_error_value(logs)
        geo_mean = 2.0**mean_log
        lower = geo_mean - float(2.0 ** (mean_log - err_log))
        upper = float(2.0 ** (mean_log + err_log)) - geo_mean
        return geo_mean, lower, upper

    def _log_error_value(self, logs: np.ndarray) -> float:
        """Error-bar magnitude in log2 space for the configured error type."""
        n = logs.size
        if n == 0:
            return 0.0
        if self.config.error_bar == ErrorBarType.SEM:
            return float(np.std(logs, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        if self.config.error_bar == ErrorBarType.SD:
            return float(np.std(logs, ddof=1)) if n > 1 else 0.0
        # 95% CI
        from scipy import stats as sp_stats

        if n < 3:
            return 0.0
        se = np.std(logs, ddof=1) / np.sqrt(n)
        t_crit = sp_stats.t.ppf(0.975, df=n - 1)
        return float(se * t_crit)

    def _resolve_figsize(self) -> tuple[float, float]:
        """Resolve canvas shape, retaining legacy Auto sizing."""
        return resolve_figsize(self.config)

    def _error_interval(self, series: pd.Series) -> tuple[float, float]:
        """Mean ± error value, as seaborn's ``errorbar`` callable.

        seaborn's own ``("ci", 95)`` is a percentile bootstrap: with three
        values it is about 40% as wide as the t interval, covers the mean only
        about 75% of the time, and changes on every redraw.
        """
        mean = float(series.mean())
        half = self._error_value(series)
        return mean - half, mean + half

    def _error_value(self, series: pd.Series) -> float:
        """Half-width of the error bar for bar, line and dose-response charts.

        The 95% CI is the t interval.
        """
        vals = series.to_numpy()
        n = len(vals)
        if n == 0:
            return 0.0
        if self.config.error_bar == ErrorBarType.SEM:
            return float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        if self.config.error_bar == ErrorBarType.SD:
            return float(np.std(vals, ddof=1)) if n > 1 else 0.0
        # 95% CI
        from scipy import stats as sp_stats

        if n < 3:
            return 0.0
        se = np.std(vals, ddof=1) / np.sqrt(n)
        t_crit = sp_stats.t.ppf(0.975, df=n - 1)
        return float(se * t_crit)
