"""Drawing values the chart builders use, kept in one place.

The theme (``styles``) sets matplotlib's own defaults: fonts, axis lines,
ticks and background. A :class:`Look` holds everything the chart builders
draw themselves: fills, edges, error bars, points and reference lines.

Each figure records the :class:`~xstars.config.LookVersion` it was made
with, so redrawing an older figure uses its original values.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.colors import to_rgb

from .config import (
    FIGURE_SIZE_SCALE,
    ChartType,
    FigureStyle,
    JournalPalette,
    LookVersion,
    PrismConfig,
)

RGB = tuple[float, float, float]


@dataclass(frozen=True)
class Look:
    # Text. ``named_fonts`` writes the installed font names into each text
    # element; without it the text keeps the generic "sans-serif", which the
    # saved file resolves with matplotlib's defaults (DejaVu Sans).
    named_fonts: bool
    legend_font_size: float = 8.0
    note_font_size: float = 9.0  # IC50 labels
    stars_font_scale: float = 1.1  # comparison stars, times font.size
    p_value_font_scale: float = 0.9  # written-out p-values, times font.size
    # Axes, ticks, text, brackets and stars on a light background. None keeps
    # the theme's colors; the Dark theme always keeps its own.
    ink: str | None = None
    # Type sizes and line widths without a journal preset; empty keeps the
    # theme's.
    size_rc: MappingProxyType[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    # Bars and violins
    fill_alpha: float = 0.7
    fill_saturation: float = 0.75  # 1 keeps the palette colors as they are
    edge_color: str = "black"
    edge_width: float = 0.8

    # Error bars. Bar charts give the cap as a share of the bar width and
    # the line width as a multiple of the theme's line width.
    bar_cap_share: float = 0.15
    bar_error_color: str = ".26"
    bar_error_width_scale: float = 1.5
    cap_size: float = 4.0  # points
    error_color: str = "black"  # qPCR fold-change bars
    error_width: float = 1.0  # qPCR fold-change bars
    mean_cap_width: float = 1.2  # line charts and dose means

    # Raw values and means
    point_color: str = "black"
    line_width: float = 1.5
    mean_marker_size: float = 6.0

    # Dose-response wells and boxes
    well_edge_color: str = "0.45"
    well_edge_width: float = 0.9
    box_fill_alpha: float = 0.25
    box_edge_width: float = 1.0
    median_width: float = 1.8
    legend_frame_alpha: float = 0.85

    # Reference lines (IC50)
    reference_color: str = "gray"
    reference_width: float = 0.8

    # Standard curve
    standard_point_area: float = 30.0  # points squared

    # ── From 1.6: every group in its own color ──────────────────────────
    # With ``group_colors``, bars, violins and boxes are filled with
    # ``fill_share`` of the group's color over the background and outlined
    # in the color itself; error bars, medians and quartiles are
    # ``line_shade`` times the color, and raw values are hollow circles
    # outlined ``point_shade`` times the color, laid out as a beeswarm.
    group_colors: bool = False
    fill_share: float = 1.0
    line_shade: float = 1.0
    point_shade: float = 1.0
    group_edge_width: float = 1.3  # outlines, error bars, whiskers; points
    group_cap_size: float = 4.0  # half the cap length, points
    median_line_width: float = 2.0  # violins and boxes
    quartile_line_width: float = 1.0  # violins, dashed
    quartile_dashes: tuple[float, float] = (3.0, 2.0)  # in line widths
    # Raw values, by chart: marker diameter and outline, points.
    point_sizes: MappingProxyType[ChartType, tuple[float, float]] = field(default_factory=lambda: MappingProxyType({}))
    swarm_gap: float = 1.05  # beeswarm spacing, times the marker's width
    # Line charts and dose curves: a single color, the palette's first after
    # the control's gray; raw values ``raw_share`` of it, means solid with
    # a ring of background.
    raw_share: float = 1.0
    mean_ring_width: float = 1.0

    # From 1.6: the plot area has a fixed size and the canvas fits around it.
    sized_plot: bool = False
    plot_height: float = 1.9  # inches, about 48 mm
    group_width: MappingProxyType[ChartType, float] = field(default_factory=lambda: MappingProxyType({}))  # inches
    curve_plot_width: float = 2.5  # dose curves, inches
    x_pad: float = 0.055  # beyond the outer groups, in group spacings
    group_name_pad: float = 5.6  # spine to group names, points
    # The y-axis grows for brackets while the data fills this much of it.
    min_data_share: float = 0.75
    canvas_pad: float = 0.06  # around the drawing, inches
    box_width: float = 0.6  # boxes, in group spacings
    whisker_cap: float = 0.25  # box whisker ends, in group spacings
    bar_width: float = 0.63  # bars, in group spacings

    # From 1.6, dose curves: y from -5 to 115 for percentages, the dose
    # axis ``dose_pad`` of its span wider on each side, IC50 marked with
    # dashed lines to the curve and noted in the top right corner.
    dose_pad: float = 0.084
    well_spread: float = 6.2  # wells side by side, up to this far each way, points
    reference_alpha: float = 1.0
    reference_dashes: tuple[float, float] | None = None  # in line widths
    note_offset: tuple[float, float] = (8.5, 5.5)  # from the top right, points

    # From 1.6: brackets without feet, each just above the groups it spans.
    brackets_over_groups: bool = False
    bracket_gap: float = 6.5  # above the highest value spanned, points
    bracket_stack_gap: float = 5.3  # above a lower bracket's label, points
    bracket_inset: float = 0.07  # in group spacings
    bracket_foot: float = 5.0  # short ends, when chosen, points
    stars_baseline: float = 0.3  # above the line, points
    text_baseline: float = 3.3  # "ns" and p-values, above the line, points
    ns_font_scale: float | None = None  # None: as the stars
    bold_stars: bool = True

    # From 1.6, the figure style (see FigureStyle) and the gray palette,
    # whose groups are outlined in near-black.
    style: FigureStyle = FigureStyle.TINT
    mono: bool = False
    solid_ink: str = "#1A1A1A"  # outlines in the solid style
    solid_shade: float = 0.45  # error bars, medians and quartiles, solid style
    mono_ink: str = "#222222"  # outlines and summary lines, gray palette
    mono_dark: str = "#111111"  # line and dose error bars, gray palette
    mono_curve: str = "#333333"  # line and dose curves, gray palette

    def face(self, color: str) -> RGB:
        """Fill of a bar, violin or box drawn in *color*, by figure style."""
        if self.style is FigureStyle.OPEN:
            return self.tint(color, 0.0)
        if self.style is FigureStyle.SOLID or self.mono:
            return _rgb(np.array(to_rgb(color)))
        return self.fill(color)

    def edge(self, color: str) -> str:
        """Outline of a bar, violin or box, and its whiskers."""
        if self.mono:
            return self.mono_ink
        return self.solid_ink if self.style is FigureStyle.SOLID else color

    def point_edge(self, color: str) -> str | RGB:
        """Outline of the hollow raw-value points of a group."""
        if self.mono:
            return self.mono_ink
        if self.style is FigureStyle.SOLID:
            return self.solid_ink
        return self.shade(color, self.point_shade)

    def stroke(self, color: str) -> str | RGB:
        """Error bars, medians and quartiles of a group, over its fill."""
        if self.mono:
            return self.mono_ink
        if self.style is FigureStyle.SOLID:
            return self.shade(color, self.solid_shade)
        return self.shade(color, self.line_shade)

    def dark(self, color: str) -> str | RGB:
        """Error bars over the means of a line or dose curve in *color*."""
        return self.mono_dark if self.mono else self.shade(color, self.line_shade)

    def fill(self, color: str) -> RGB:
        """Fill for a group drawn in *color*, over the current plot background."""
        return _rgb(self.fill_share * np.array(to_rgb(color))
                    + (1.0 - self.fill_share) * _background())

    def shade(self, color: str, share: float) -> RGB:
        """*color* darkened to *share* of itself."""
        return _rgb(share * np.array(to_rgb(color)))

    def tint(self, color: str, share: float) -> RGB:
        """*share* of *color* over the plot background."""
        return _rgb(share * np.array(to_rgb(color)) + (1.0 - share) * _background())


def _background() -> np.ndarray:
    background = mpl.rcParams["axes.facecolor"]
    return np.array(to_rgb("white" if background == "none" else background))


def _rgb(values: np.ndarray) -> RGB:
    red, green, blue = (float(v) for v in np.clip(values, 0.0, 1.0))
    return red, green, blue


# Standard size: axis titles 10 pt, group names 9 pt, values 8 pt.
STANDARD_RC = MappingProxyType({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.pad": 3.0,
    "axes.labelpad": 5.0,
    "ytick.major.pad": 3.0,
    "lines.linewidth": 1.5,
})

LOOKS: dict[LookVersion, Look] = {
    LookVersion.V1_5: Look(named_fonts=False),
    LookVersion.V1_6: Look(
        named_fonts=True,
        ink="#3A3F46",
        size_rc=STANDARD_RC,
        fill_alpha=1.0,
        fill_saturation=1.0,
        legend_font_size=8.0,
        line_width=2.0,
        reference_color="gray",
        reference_width=0.9,
        reference_alpha=0.8,
        reference_dashes=(3.8, 2.8),
        group_colors=True,
        fill_share=0.38,
        line_shade=0.72,
        point_shade=0.8,
        point_sizes=MappingProxyType({
            ChartType.BAR_SCATTER: (4.5, 0.9),
            ChartType.VIOLIN: (2.55, 0.6),
            ChartType.BOX: (2.55, 0.6),
            ChartType.LINE: (3.5, 0.85),
        }),
        raw_share=0.6,
        mean_marker_size=6.5,
        sized_plot=True,
        group_width=MappingProxyType({
            ChartType.BAR_SCATTER: 0.52,
            ChartType.VIOLIN: 0.6,
            ChartType.BOX: 0.6,
            ChartType.LINE: 0.6,
        }),
        brackets_over_groups=True,
        ns_font_scale=0.9,
        bold_stars=False,
    ),
}


# Lengths in points or inches: scaled with the figure size. Shares, ratios and
# spacings measured in group widths are not.
_LENGTHS = (
    "legend_font_size", "note_font_size", "edge_width", "cap_size", "error_width",
    "mean_cap_width", "line_width", "mean_marker_size", "well_edge_width",
    "box_edge_width", "median_width", "reference_width", "group_edge_width",
    "group_cap_size", "median_line_width", "quartile_line_width", "mean_ring_width",
    "plot_height", "curve_plot_width", "group_name_pad", "canvas_pad", "well_spread",
    "bracket_gap", "bracket_stack_gap", "bracket_foot", "stars_baseline", "text_baseline",
)


def scaled(look: Look, k: float) -> Look:
    """*look* with its text, lines, points and plot area *k* times the size."""
    if k == 1.0:
        return look
    changes: dict[str, Any] = {name: getattr(look, name) * k for name in _LENGTHS}
    changes["standard_point_area"] = look.standard_point_area * k * k
    changes["note_offset"] = tuple(v * k for v in look.note_offset)
    changes["size_rc"] = MappingProxyType({
        key: value * k if isinstance(value, (int, float)) else value
        for key, value in look.size_rc.items()
    })
    changes["point_sizes"] = MappingProxyType({
        chart: (size * k, edge * k) for chart, (size, edge) in look.point_sizes.items()
    })
    changes["group_width"] = MappingProxyType({
        chart: width * k for chart, width in look.group_width.items()
    })
    return replace(look, **changes)


def look_for(config: PrismConfig) -> Look:
    """The drawing values for *config*'s figure.

    From 1.6 the figure style, the gray palette and the size change them;
    figures made before 1.6 keep their recorded values.
    """
    look = LOOKS[config.look_version]
    if config.look_version is LookVersion.V1_5:
        return look
    look = replace(
        look,
        style=config.figure_style,
        mono=config.journal_palette is JournalPalette.GRAY,
    )
    return scaled(look, FIGURE_SIZE_SCALE[config.figure_size])


assert {f.name for f in fields(Look)} >= set(_LENGTHS)
