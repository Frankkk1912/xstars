"""Drawing values the chart builders use, kept in one place.

The theme (``styles``) sets matplotlib's own defaults: fonts, axis lines,
ticks and background. A :class:`Look` holds everything the chart builders
draw themselves: fills, edges, error bars, points and reference lines.

Each figure records the :class:`~xstars.config.LookVersion` it was made
with, so redrawing an older figure uses its original values.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import LookVersion, PrismConfig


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


LOOKS: dict[LookVersion, Look] = {
    LookVersion.V1_5: Look(named_fonts=False),
    # Same shapes as 1.5; text uses the chosen fonts (with Chinese
    # fallbacks) and fills use the palette colors unchanged.
    LookVersion.V1_6: Look(named_fonts=True, fill_saturation=1.0),
}


def look_for(config: PrismConfig) -> Look:
    """The drawing values for *config*'s figure."""
    return LOOKS[config.look_version]
