"""Geometry for figures drawn with the 1.6 look.

The plot area has a fixed size in inches; the canvas fits around whatever
is drawn. Everything here works in points, so a figure looks the same at
any export resolution.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_STEPS = (1.0, 2.0, 2.5, 5.0)


def nice_axis(low: float, high: float, max_steps: int = 4) -> tuple[float, float, float]:
    """(bottom, top, step) of round ticks covering *low* to *high*.

    The step is 1, 2, 2.5 or 5 times a power of ten: the smallest that
    needs at most *max_steps* intervals. The bottom is 0 unless a value is
    negative.
    """
    low, high = min(low, 0.0), max(high, 0.0)
    if high <= low:
        high = low + 1.0
    magnitude = math.floor(math.log10(high - low))
    for exponent in range(magnitude - 1, magnitude + 2):
        for mantissa in _STEPS:
            step = mantissa * 10.0**exponent
            bottom = math.floor(low / step + 1e-9) * step
            top = math.ceil(high / step - 1e-9) * step
            if round((top - bottom) / step) <= max_steps:
                return bottom, top, step
    step = 10.0 ** (magnitude + 1)
    return math.floor(low / step) * step, math.ceil(high / step) * step, step


def beeswarm(values_pt: np.ndarray, diameter_pt: float, spread: float = 1.05) -> np.ndarray:
    """Sideways offsets that keep points of *diameter_pt* from overlapping.

    Points are placed from the lowest value up, each at the free position
    closest to the center: the layout seaborn's swarm plot uses, so the
    same values always give the same picture.
    """
    order = np.argsort(values_pt, kind="stable")
    placed_x: list[float] = []
    placed_y: list[float] = []
    offsets = np.zeros(len(values_pt))
    for index in order:
        y = float(values_pt[index])
        neighbors = [
            (px, py) for px, py in zip(placed_x, placed_y, strict=True)
            if y - py < diameter_pt
        ]
        candidates = [0.0]
        left_first = True
        for px, py in reversed(neighbors):
            dx = math.sqrt(max(diameter_pt**2 - (y - py) ** 2, 0.0)) * spread
            pair = [px - dx, px + dx] if left_first else [px + dx, px - dx]
            candidates.extend(pair)
            left_first = not left_first
        chosen = 0.0
        for x in sorted(candidates, key=abs):
            if all((x - px) ** 2 + (y - py) ** 2 >= diameter_pt**2 - 1e-9
                   for px, py in neighbors):
                chosen = x
                break
        offsets[index] = chosen
        placed_x.append(chosen)
        placed_y.append(y)
    return offsets


def place_plot(fig: Figure, ax: Axes, width: float, height: float,
               left: float, bottom: float) -> None:
    """Put a *width* x *height* inch plot area at (*left*, *bottom*) inches."""
    fig_width, fig_height = fig.get_size_inches()
    ax.set_position((left / fig_width, bottom / fig_height,
                     width / fig_width, height / fig_height))


def fit_canvas_to_plot(fig: Figure, ax: Axes, width: float, height: float,
                       pad: float) -> None:
    """Size the canvas to the drawing plus *pad*, keeping the plot area."""
    left, bottom = 1.0, 1.0
    fig.set_size_inches(width + 2.0, height + 2.0)
    place_plot(fig, ax, width, height, left, bottom)
    for _ in range(4):
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        box = fig.get_tightbbox(renderer)
        new_left = left - box.x0 + pad
        new_bottom = bottom - box.y0 + pad
        new_size = (box.width + 2 * pad, box.height + 2 * pad)
        unchanged = (
            abs(new_left - left) < 1e-4 and abs(new_bottom - bottom) < 1e-4
            and np.allclose(new_size, fig.get_size_inches(), atol=1e-4)
        )
        left, bottom = new_left, new_bottom
        fig.set_size_inches(*new_size)
        place_plot(fig, ax, width, height, left, bottom)
        if unchanged:
            break


def text_width_pt(text: str, size: float) -> float:
    """Width of *text* in the current font at *size* points."""
    if not text:
        return 0.0
    extents = TextPath(
        (0, 0), text, size=size, prop=FontProperties(family=rcParams["font.family"])
    ).get_extents()
    return float(extents.x1 - min(extents.x0, 0.0))


def wrap_label(text: str, width_pt: float, size: float) -> str:
    """Break *text* at spaces so each line fits in *width_pt* when possible."""
    words = text.split()
    if len(words) < 2 or text_width_pt(text, size) <= width_pt:
        return text
    lines = [words[0]]
    for word in words[1:]:
        joined = f"{lines[-1]} {word}"
        if text_width_pt(joined, size) <= width_pt:
            lines[-1] = joined
        else:
            lines.append(word)
    return "\n".join(lines)


def violin_density(values: np.ndarray, gridsize: int = 100, cut: float = 2.0
                   ) -> tuple[np.ndarray, np.ndarray] | None:
    """Kernel density outline of one violin: (values, density).

    Scott's bandwidth, tails *cut* bandwidths past the data (not below
    zero when no value is negative). None when the values have no spread.
    """
    from scipy.stats import gaussian_kde

    values = np.asarray(values, dtype=float)
    if values.size < 2 or float(np.ptp(values)) == 0.0:
        return None
    try:
        kde = gaussian_kde(values, bw_method="scott")
    except np.linalg.LinAlgError:
        return None
    bandwidth = float(np.sqrt(kde.covariance.squeeze()))
    low = float(values.min()) - cut * bandwidth
    if values.min() >= 0:
        low = max(low, 0.0)
    high = float(values.max()) + cut * bandwidth
    support = np.linspace(low, high, gridsize)
    return support, kde(support)
