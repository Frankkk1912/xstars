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
    BaseTheme,
    ExperimentPreset,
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
    dark = PrismConfig(base_theme=BaseTheme.DARK, journal_preset=JournalPreset.NATURE)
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

    threads = [threading.Thread(target=draw, args=(c,)) for c in (dark, plain) * 2]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(drawn) == 20
    for config, figure in drawn:
        ax = figure.axes[0]
        is_dark = config is dark
        assert to_rgb(ax.get_facecolor()) == to_rgb("#2d2d2d" if is_dark else "white")
        tick = ax.yaxis.get_major_ticks()[0].label1
        assert tick.get_fontsize() == (6 if is_dark else 8)
        assert ax.yaxis.label.get_fontsize() == (7 if is_dark else 10)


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


def test_journal_font_order_is_kept():
    figure = _plot(PrismConfig(journal_preset=JournalPreset.SCIENCE))
    family = figure.axes[0].yaxis.label.get_fontfamily()
    assert family == font_family(["Helvetica", "Arial", "DejaVu Sans"])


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
    config = PrismConfig(look_version=LookVersion.V1_5)
    first = _bar_colors(_plot(config, stats=False))[0]
    assert first == pytest.approx(to_rgb("#3274a1"), abs=2 / 255)


def test_default_palette_is_the_settings_window_default():
    assert PrismConfig().palette == get_palette(PalettePreset.DEFAULT, JournalPalette.DEFAULT)


# ── Look versions ────────────────────────────────────────────────────────


def test_every_look_version_has_values():
    assert set(LOOKS) == set(LookVersion)
    assert look_for(PrismConfig()) is LOOKS[LookVersion.V1_6]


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
