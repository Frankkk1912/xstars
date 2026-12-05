"""The 1.6 look: plot area size, round axes, beeswarms, brackets and colors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from xstars.config import ChartType, ComparisonMode, JournalPalette, PalettePreset, PrismConfig
from xstars.figure_parts import beeswarm, nice_axis, violin_density, wrap_label
from xstars.look import LOOKS
from xstars.plot_engine import PlotEngine
from xstars.stats_engine import StatsEngine
from xstars.styles import get_palette

LOOK = LOOKS[PrismConfig().look_version]


def _groups(n_groups: int = 4, n: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    names = ["Control", "Low", "Mid", "High", "E", "F", "G", "H"][:n_groups]
    return pd.DataFrame({name: rng.normal(1 + i, 0.15, n) for i, name in enumerate(names)})


def _plot(chart: ChartType = ChartType.BAR_SCATTER, df: pd.DataFrame | None = None,
          stats: bool = True) -> Figure:
    config = PrismConfig(
        chart_type=chart,
        palette=get_palette(PalettePreset.DEFAULT, JournalPalette.XSTARS),
        comparisons=ComparisonMode.VS_CONTROL,
        control_group="Control",
    )
    df = _groups() if df is None else df
    result = StatsEngine(config).analyze(df) if stats else None
    return PlotEngine(config).plot(df, result)


def _plot_size(figure: Figure) -> tuple[float, float]:
    box = figure.axes[0].get_position()
    width, height = figure.get_size_inches()
    return box.width * width, box.height * height


# ── Round axes ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(("low", "high", "expected"), [
    (0.0, 3.3, (0.0, 4.0, 1.0)),
    (0.0, 23.6, (0.0, 30.0, 10.0)),
    (0.0, 1.9, (0.0, 2.0, 0.5)),
    (0.0, 2.2, (0.0, 3.0, 1.0)),
    (0.0, 0.031, (0.0, 0.04, 0.01)),
    (-3.0, 7.0, (-5.0, 10.0, 5.0)),
])
def test_axes_end_on_round_ticks(low, high, expected):
    assert nice_axis(low, high) == pytest.approx(expected)


def test_axes_use_at_most_four_intervals():
    for high in np.linspace(0.11, 980, 157):
        bottom, top, step = nice_axis(0.0, float(high))
        assert bottom == 0.0
        assert top >= high
        assert round((top - bottom) / step) <= 4


# ── Beeswarm ─────────────────────────────────────────────────────────────


def test_beeswarm_points_do_not_overlap():
    values = np.random.default_rng(1).normal(0, 6, 40)
    offsets = beeswarm(values, 4.5)
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            distance = np.hypot(offsets[i] - offsets[j], values[i] - values[j])
            assert distance >= 4.5 - 1e-6


def test_beeswarm_is_the_same_every_time_and_centers_lone_points():
    values = np.array([0.0, 20.0, 40.0, 1.0])
    first = beeswarm(values, 4.5)
    assert np.array_equal(first, beeswarm(values, 4.5))
    assert first[1] == first[2] == 0.0


# ── Labels and violins ───────────────────────────────────────────────────


def test_long_group_names_wrap_at_spaces():
    assert wrap_label("Vehicle", 40, 9) == "Vehicle"
    assert "\n" in wrap_label("Vehicle control long name", 50, 9)
    assert wrap_label("Supercalifragilistic", 10, 9) == "Supercalifragilistic"


def test_violins_stop_at_zero_for_positive_values():
    support, density = violin_density(np.array([0.2, 0.5, 0.9, 1.4, 2.0]))
    assert support.min() == 0.0
    assert density.shape == support.shape
    assert violin_density(np.array([1.0, 1.0, 1.0])) is None


# ── Figures ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("chart", [ChartType.BAR_SCATTER, ChartType.VIOLIN,
                                   ChartType.BOX, ChartType.LINE])
def test_plot_area_has_a_fixed_height_and_a_width_per_group(chart):
    for n_groups in (2, 4, 8):
        width, height = _plot_size(_plot(chart, _groups(n_groups)))
        assert height == pytest.approx(LOOK.plot_height, abs=1e-3)
        assert width == pytest.approx(n_groups * LOOK.group_width[chart], abs=1e-3)


def test_bars_are_light_fills_outlined_in_the_group_color():
    config_palette = get_palette(PalettePreset.DEFAULT, JournalPalette.XSTARS)
    bars = [patch for patch in _plot(stats=False).axes[0].patches]
    assert len(bars) == 4
    for bar, color in zip(bars, config_palette, strict=False):
        rgb = np.array(to_rgb(color))
        expected_fill = LOOK.fill_share * rgb + (1 - LOOK.fill_share)
        assert to_rgb(bar.get_facecolor()) == pytest.approx(tuple(expected_fill), abs=1e-6)
        assert to_rgb(bar.get_edgecolor()) == pytest.approx(tuple(rgb), abs=1e-6)


def test_raw_values_are_hollow_circles():
    figure = _plot(stats=False)
    points = [c for c in figure.axes[0].collections if len(c.get_offsets()) == 6]
    assert len(points) == 4
    for collection in points:
        assert to_rgb(collection.get_facecolor()[0]) == (1.0, 1.0, 1.0)


def test_brackets_have_no_feet_and_sit_above_their_groups():
    figure = _plot()
    ax = figure.axes[0]
    brackets = [line for line in ax.lines
                if isinstance(line, Line2D) and len(line.get_ydata()) == 2
                and line.get_ydata()[0] == line.get_ydata()[1]
                and line.get_xdata()[0] != line.get_xdata()[1]]
    assert brackets, "no comparison brackets drawn"
    for line in brackets:
        left, right = sorted(line.get_xdata())
        assert left > -0.5 and right < len(_groups().columns)


def test_box_chart_draws_a_box_per_group():
    figure = _plot(ChartType.BOX, stats=False)
    boxes = [patch for patch in figure.axes[0].patches]
    assert len(boxes) == 4


def _brackets(ax) -> list[tuple[float, float, float]]:
    return [
        (min(line.get_xdata()), max(line.get_xdata()), line.get_ydata()[0])
        for line in ax.lines
        if len(line.get_ydata()) == 2 and line.get_ydata()[0] == line.get_ydata()[1]
        and line.get_xdata()[0] != line.get_xdata()[1]
    ]


def test_wider_brackets_stack_above_the_ones_they_cover():
    brackets = _brackets(_plot().axes[0])
    assert len(brackets) == 3
    for left, right, y in brackets:
        for other_left, other_right, other_y in brackets:
            if (left, right) != (other_left, other_right) and left <= other_left \
                    and other_right <= right:
                assert y > other_y


def test_negative_data_keeps_its_lower_limit():
    df = _groups() - 2.0
    ax = _plot(df=df).axes[0]
    assert ax.get_ylim()[0] <= float(df.min().min())
    # Each bracket clears the values of the groups it spans.
    for left, right, y in _brackets(ax):
        spanned = df.iloc[:, round(left):round(right) + 1]
        assert y > float(spanned.max().max())


@pytest.mark.parametrize("chart", [ChartType.BAR_SCATTER, ChartType.VIOLIN,
                                   ChartType.BOX, ChartType.LINE])
def test_everything_drawn_fits_on_the_canvas(chart):
    figure = _plot(chart, _groups(8))
    renderer = figure.canvas.get_renderer()
    canvas = figure.bbox
    for text in [*figure.axes[0].texts, *figure.axes[0].get_xticklabels(),
                 figure.axes[0].yaxis.label]:
        box = text.get_window_extent(renderer)
        assert canvas.x0 - 1 <= box.x0 and box.x1 <= canvas.x1 + 1
        assert canvas.y0 - 1 <= box.y0 and box.y1 <= canvas.y1 + 1


@pytest.mark.parametrize("chart", [ChartType.BAR_SCATTER, ChartType.LINE])
def test_error_bars_are_drawn_over_the_points_and_means(chart):
    ax = _plot(chart, stats=False).axes[0]
    bars = [c for c in ax.collections if type(c).__name__ == "LineCollection"]
    assert bars, "no error bars drawn"
    error_z = min(c.get_zorder() for c in bars)
    points_z = max(c.get_zorder() for c in ax.collections if c not in bars)
    means_z = max((line.get_zorder() for line in ax.lines if line.get_marker() == "o"),
                  default=0.0)
    assert error_z > points_z and error_z > means_z
