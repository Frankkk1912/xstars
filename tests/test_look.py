"""Drawing values, fonts, palette colors and figures outside pyplot."""

from __future__ import annotations

import sys
import threading

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from xstars import artifacts
from xstars.application import export
from xstars.application.analysis import plot_standard_curve
from xstars.config import (
    DEFAULT_PALETTE,
    BaseTheme,
    ExperimentPreset,
    FigureSize,
    FigureStyle,
    JournalPalette,
    JournalPreset,
    LookVersion,
    PalettePreset,
    PrismConfig,
)
from xstars.look import LOOKS, look_for
from xstars.plot_engine import PlotEngine
from xstars.presets.cck8 import CCK8FitInfo
from xstars.stats_engine import StatsEngine
from xstars.styles import CJK_FONTS, LAST_RESORT_FONT, font_family, get_palette


def _groups(names=("Control", "Low", "High"), n=5) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame({name: rng.normal(10 + i, 1, n) for i, name in enumerate(names)})


def _plot(config: PrismConfig, df: pd.DataFrame | None = None, stats: bool = True) -> Figure:
    df = _groups() if df is None else df
    result = StatsEngine(config).analyze(df) if stats else None
    return PlotEngine(config).plot(df, result)


def _dose_config() -> PrismConfig:
    config = PrismConfig(experiment_preset=ExperimentPreset.CCK8, preset_dose_box=True)
    config.ic50_fit_info = CCK8FitInfo(
        concentrations=[0.1, 1.0, 10.0, 100.0],
        fit_params={"method": "three_pl", "bottom": 5.0, "midpoint": 10.0,
                    "hill": 1.0, "ic50": 10.0},
        dose_col_names=["a", "b", "c", "d"],
        style=2,
    )
    return config


# ── Figures outside pyplot ───────────────────────────────────────────────


def test_no_chart_leaves_a_pyplot_figure_open():
    before = plt.get_fignums()
    _plot(PrismConfig())
    dose = pd.DataFrame({c: [95.0, 90.0, 92.0] for c in "abcd"})
    PlotEngine(_dose_config()).plot(dose)
    standards = pd.DataFrame({"0": [0.05], "10": [0.2], "100": [0.9], "1000": [2.0]})
    plot_standard_curve(standards, PrismConfig())
    artifacts.build_standard_curve_figure(
        [0, 10, 100, 1000], [0.05, 0.2, 0.9, 2.0],
        {"method": "linear", "params": {"slope": 0.002, "intercept": 0.05}},
        PrismConfig(),
    )
    assert plt.get_fignums() == before


def test_charts_can_be_drawn_in_a_background_thread():
    """pyplot's macOS backend refuses figures outside the main thread."""
    results: list[object] = []

    def draw() -> None:
        try:
            results.append(_plot(PrismConfig()))
        except Exception as exc:  # reported below
            results.append(exc)

    thread = threading.Thread(target=draw)
    thread.start()
    thread.join()
    assert len(results) == 1
    assert isinstance(results[0], Figure), results[0]


@pytest.fixture
def frequent_thread_switches():
    """Without the style lock, about half the figures below mix styles."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    yield
    sys.setswitchinterval(interval)


@pytest.mark.usefixtures("frequent_thread_switches")
def test_threads_drawing_in_different_styles_do_not_mix_them():
    big = PrismConfig(figure_size=FigureSize.SLIDES, frame=True)
    plain = PrismConfig()
    barrier = threading.Barrier(4)
    drawn: list[tuple[PrismConfig, Figure]] = []
    errors: list[Exception] = []

    def draw(config: PrismConfig) -> None:
        try:
            barrier.wait()
            for _ in range(5):
                drawn.append((config, _plot(config, stats=False)))
        except Exception as exc:  # reported below
            errors.append(exc)

    threads = [threading.Thread(target=draw, args=(c,)) for c in (big, plain) * 2]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(drawn) == 20
    for config, figure in drawn:
        ax = figure.axes[0]
        is_big = config is big
        assert ax.spines["top"].get_visible() is is_big
        tick = ax.yaxis.get_major_ticks()[0].label1
        assert tick.get_fontsize() == pytest.approx(8 * 1.6 if is_big else 8)
        assert ax.yaxis.label.get_fontsize() == pytest.approx(16 if is_big else 10)


# ── Fonts ────────────────────────────────────────────────────────────────


def test_font_family_lists_installed_fonts_once_and_ends_with_dejavu():
    family = font_family(["No Such Font", "DejaVu Sans", LAST_RESORT_FONT])
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    assert "No Such Font" not in family
    assert family[-1] == LAST_RESORT_FONT
    assert len(family) == len(set(family))
    assert all(name in installed for name in family)


def test_new_figures_name_the_installed_fonts():
    figure = _plot(PrismConfig())
    family = figure.axes[0].yaxis.label.get_fontfamily()
    assert family == font_family(["Arial", "Helvetica", "DejaVu Sans"])
    tick = figure.axes[0].xaxis.get_major_ticks()[0].label1
    assert tick.get_fontfamily() == family


def test_journal_typography_no_longer_changes_new_figures():
    figure = _plot(PrismConfig(journal_preset=JournalPreset.SCIENCE))
    label = figure.axes[0].yaxis.label
    assert label.get_fontfamily() == font_family(["Arial", "Helvetica", "DejaVu Sans"])
    assert label.get_fontsize() == 10


def test_chinese_group_names_get_a_chinese_font():
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    if not installed & set(CJK_FONTS):
        pytest.skip("no Chinese font installed")
    figure = _plot(PrismConfig(), _groups(("对照组", "低剂量", "高剂量")), stats=False)
    label = figure.axes[0].xaxis.get_major_ticks()[0].label1
    has_glyph = []
    for name in label.get_fontfamily():
        path = font_manager.findfont(
            font_manager.FontProperties(family=name), fallback_to_default=False
        )
        has_glyph.append(ord("对") in font_manager.get_font(path).get_charmap())
    assert any(has_glyph)


def test_figures_from_before_1_6_keep_the_generic_font():
    config = PrismConfig(look_version=LookVersion.V1_5)
    figure = _plot(config)
    assert figure.axes[0].yaxis.label.get_fontfamily() == ["sans-serif"]


# ── Palette colors ───────────────────────────────────────────────────────


def _bar_colors(figure: Figure) -> list[tuple[float, float, float]]:
    return [to_rgb(patch.get_facecolor()) for patch in figure.axes[0].patches]


def _tint(color: str) -> tuple[float, float, float]:
    share = LOOKS[LookVersion.V1_6].fill_share
    red, green, blue = (share * v + (1 - share) for v in to_rgb(color))
    return red, green, blue


def test_bars_are_outlined_in_the_palette_colors_and_filled_with_a_tint():
    config = PrismConfig()
    edges = [pytest.approx(to_rgb(c)) for c in config.palette[:3]]
    fills = [pytest.approx(_tint(c)) for c in config.palette[:3]]

    def check(figure: Figure) -> None:
        patches = figure.axes[0].patches
        assert [to_rgb(p.get_edgecolor()) for p in patches] == edges
        assert _bar_colors(figure) == fills

    check(_plot(config, stats=False))
    qpcr = PrismConfig(experiment_preset=ExperimentPreset.QPCR)
    fold = pd.DataFrame({"Control": [1.0, 1.1, 0.9], "siA": [0.5, 0.6, 0.4], "siB": [2.0, 2.2, 1.8]})
    check(_plot(qpcr, fold, stats=False))


def test_violins_are_outlined_in_the_palette_colors_and_filled_with_a_tint():
    from xstars.config import ChartType

    config = PrismConfig(chart_type=ChartType.VIOLIN)
    figure = _plot(config, stats=False)
    bodies = figure.axes[0].collections[:3]
    assert [to_rgb(b.get_facecolor()[0]) for b in bodies] == [
        pytest.approx(_tint(c)) for c in config.palette[:3]
    ]
    assert [to_rgb(b.get_edgecolor()[0]) for b in bodies] == [
        pytest.approx(to_rgb(c)) for c in config.palette[:3]
    ]


def test_figures_from_before_1_6_keep_their_lighter_bars():
    config = PrismConfig(look_version=LookVersion.V1_5, palette=list(DEFAULT_PALETTE))
    first = _bar_colors(_plot(config, stats=False))[0]
    assert first == pytest.approx(to_rgb("#3274a1"), abs=2 / 255)


def test_default_palette_is_the_settings_window_default():
    config = PrismConfig()
    assert config.journal_palette is JournalPalette.XSTARS
    assert config.palette == get_palette(PalettePreset.DEFAULT, JournalPalette.XSTARS)


# ── Look versions ────────────────────────────────────────────────────────


def test_every_look_version_has_values():
    assert set(LOOKS) == set(LookVersion)
    assert look_for(PrismConfig()) == LOOKS[LookVersion.V1_6]


def test_look_version_is_not_a_saved_setting(tmp_path):
    path = tmp_path / "settings.json"
    PrismConfig(look_version=LookVersion.V1_5).save(path)
    assert "look_version" not in path.read_text(encoding="utf-8")
    assert PrismConfig.load(path).look_version is LookVersion.V1_6


def test_saved_figures_without_a_look_version_redraw_with_the_1_5_look():
    snapshot = artifacts._config_to_dict(PrismConfig())
    assert snapshot["look_version"] == "1.6"
    assert artifacts._config_from_dict(snapshot).look_version is LookVersion.V1_6
    del snapshot["look_version"]
    assert artifacts._config_from_dict(snapshot).look_version is LookVersion.V1_5


def test_render_payloads_without_a_look_version_redraw_with_the_1_5_look():
    snapshot = export._config_snapshot(PrismConfig())
    assert snapshot["look_version"] == "1.6"
    assert export._config_from_snapshot(snapshot).look_version is LookVersion.V1_6
    del snapshot["look_version"]
    assert export._config_from_snapshot(snapshot).look_version is LookVersion.V1_5


# ── Style, size and palette (from 1.6) ──────────────────────────────────


@pytest.mark.parametrize("style", list(FigureStyle))
def test_each_style_fills_and_outlines_the_bars(style):
    config = PrismConfig(figure_style=style)
    patches = _plot(config, stats=False).axes[0].patches
    colors = config.palette[:3]
    fills = {
        FigureStyle.TINT: [_tint(c) for c in colors],
        FigureStyle.OPEN: [to_rgb("white")] * 3,
        FigureStyle.SOLID: [to_rgb(c) for c in colors],
    }[style]
    edges = [to_rgb("#1A1A1A")] * 3 if style is FigureStyle.SOLID else [to_rgb(c) for c in colors]
    assert [to_rgb(p.get_facecolor()) for p in patches] == [pytest.approx(f) for f in fills]
    assert [to_rgb(p.get_edgecolor()) for p in patches] == [pytest.approx(e) for e in edges]


def test_error_bars_are_a_shade_darker_and_drawn_above_the_points():
    config = PrismConfig()
    ax = _plot(config, stats=False).axes[0]
    look = LOOKS[LookVersion.V1_6]
    from matplotlib.collections import LineCollection, PathCollection

    bars = [c for c in ax.collections if isinstance(c, LineCollection)]
    points = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert bars and points
    first = to_rgb(bars[0].get_color()[0])
    assert first == pytest.approx(tuple(look.line_shade * v for v in to_rgb(config.palette[0])))
    assert min(b.get_zorder() for b in bars) > max(p.get_zorder() for p in points)


def test_line_charts_put_darker_error_bars_over_the_means():
    from xstars.config import ChartType

    config = PrismConfig(chart_type=ChartType.LINE)
    ax = _plot(config, stats=False).axes[0]
    line = ax.lines[0]
    color = to_rgb(line.get_color())
    assert color == pytest.approx(to_rgb(config.palette[1]))  # not the control gray
    bars = [c for c in ax.collections if hasattr(c, "get_segments") and c.get_segments()]
    assert to_rgb(bars[0].get_color()[0]) == pytest.approx(tuple(0.72 * v for v in color))


def test_journal_palettes_keep_their_first_color_for_the_control():
    config = PrismConfig(journal_palette=JournalPalette.LANCET,
                         palette=get_palette(PalettePreset.DEFAULT, JournalPalette.LANCET))
    edge = to_rgb(_plot(config, stats=False).axes[0].patches[0].get_edgecolor())
    assert edge == pytest.approx(to_rgb(config.palette[0]))


def test_the_gray_palette_outlines_in_near_black():
    config = PrismConfig(journal_palette=JournalPalette.GRAY,
                         palette=get_palette(PalettePreset.DEFAULT, JournalPalette.GRAY))
    patches = _plot(config, stats=False).axes[0].patches
    assert {to_rgb(p.get_edgecolor()) for p in patches} == {to_rgb("#222222")}
    assert [to_rgb(p.get_facecolor()) for p in patches] == [
        pytest.approx(to_rgb(c)) for c in config.palette[:3]
    ]


@pytest.mark.parametrize(("size", "k"), [(FigureSize.PAPER, 0.7), (FigureSize.SLIDES, 1.6)])
def test_size_scales_text_lines_and_plot_area_together(size, k):
    base = look_for(PrismConfig())
    look = look_for(PrismConfig(figure_size=size))
    assert look.plot_height == pytest.approx(k * base.plot_height)
    assert look.group_edge_width == pytest.approx(k * base.group_edge_width)
    assert look.size_rc["font.size"] == pytest.approx(k * base.size_rc["font.size"])
    from xstars.config import ChartType

    chart = ChartType.BAR_SCATTER
    assert look.group_width[chart] == pytest.approx(k * base.group_width[chart])
    assert look.point_sizes[chart][0] == pytest.approx(k * base.point_sizes[chart][0])
    assert look.fill_share == base.fill_share
    ax = _plot(PrismConfig(figure_size=size), stats=False).axes[0]
    height = ax.get_position().height * ax.figure.get_figheight()
    assert height == pytest.approx(k * base.plot_height, rel=1e-3)


def test_brackets_stay_inside_a_frame():
    groups = pd.DataFrame({"Control": [1.0, 1.1, 0.9, 1.05], "A": [2.0, 2.1, 1.9, 2.05],
                           "B": [3.0, 3.2, 2.9, 3.1], "C": [3.9, 4.1, 4.0, 3.95]})
    for frame in (False, True):
        config = PrismConfig(frame=frame)
        ax = _plot(config, groups).axes[0]
        top = ax.get_ylim()[1]
        highest = max(max(line.get_ydata()) for line in ax.lines)
        if frame:
            assert ax.spines["top"].get_visible()
            assert highest <= top


def test_old_settings_files_move_to_the_three_settings(tmp_path):
    import json

    path = tmp_path / "settings.json"
    cases = [
        ({"journal_palette": "default", "palette_preset": "default"}, JournalPalette.XSTARS),
        ({"journal_palette": "nature", "palette_preset": "default"}, JournalPalette.NATURE),
        ({"journal_palette": "nature", "palette_preset": "pastel"}, JournalPalette.XSTARS),
        ({"journal_palette": "cell", "palette_preset": "colorblind"}, JournalPalette.COLORBLIND),
        ({"journal_palette": "jama"}, JournalPalette.XSTARS),
    ]
    for saved, expected in cases:
        path.write_text(json.dumps({**saved, "base_theme": "bw", "error_bar": "sd"}))
        config = PrismConfig.load(path)
        assert config.journal_palette is expected
        assert config.palette == get_palette(PalettePreset.DEFAULT, expected)
        assert config.palette_preset is PalettePreset.DEFAULT
        assert config.frame is True
        assert config.error_bar.value == "sd"
    # A file written by 1.6 keeps what it says.
    PrismConfig(journal_palette=JournalPalette.JAMA, palette=["#123456"],
                figure_style=FigureStyle.OPEN, figure_size=FigureSize.PAPER).save(path)
    config = PrismConfig.load(path)
    assert (config.journal_palette, config.palette) == (JournalPalette.JAMA, ["#123456"])
    assert (config.figure_style, config.figure_size, config.frame) == (
        FigureStyle.OPEN, FigureSize.PAPER, False)


def test_saved_figures_keep_their_style_size_and_frame():
    config = PrismConfig(figure_style=FigureStyle.SOLID, figure_size=FigureSize.SLIDES,
                         frame=True)
    for snapshot, restore in (
        (artifacts._config_to_dict(config), artifacts._config_from_dict),
        (export._config_snapshot(config), export._config_from_snapshot),
    ):
        restored = restore(snapshot)
        assert (restored.figure_style, restored.figure_size, restored.frame) == (
            FigureStyle.SOLID, FigureSize.SLIDES, True)
