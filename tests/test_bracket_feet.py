"""Bracket feet: an option from 1.6 for the brackets drawn over the groups."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from xstars.application.export import _config_from_snapshot, _config_snapshot
from xstars.config import FigureSize, PrismConfig
from xstars.look import look_for
from xstars.plot_engine import PlotEngine
from xstars.stats_engine import StatsEngine

DATA = pd.DataFrame({
    "Control": [1.0, 1.1, 0.9, 1.05, 0.95, 1.0],
    "Low": [1.4, 1.5, 1.3, 1.45, 1.35, 1.4],
    "High": [2.9, 3.0, 3.1, 2.95, 3.05, 3.0],
})


def _brackets(config: PrismConfig) -> list:
    figure = PlotEngine(config).plot(DATA, StatsEngine(config).analyze(DATA))
    ax = figure.axes[0]
    return [line for line in ax.lines if line.get_gid() == "significance_bracket"]


def test_brackets_are_flat_by_default():
    lines = _brackets(PrismConfig())
    assert lines
    assert all(len(line.get_xdata()) == 2 for line in lines)


@pytest.mark.parametrize("size", list(FigureSize))
def test_feet_drop_five_points_at_each_end(size):
    config = PrismConfig(bracket_feet=True, figure_size=size)
    lines = _brackets(config)
    assert lines
    ax = lines[0].axes
    bottom, top = ax.get_ylim()
    figure = ax.get_figure()
    data_per_pt = (top - bottom) / (ax.bbox.height * 72.0 / figure.dpi)
    foot_pt = look_for(config).bracket_foot
    assert foot_pt == pytest.approx(5.0 * {"paper": 0.7, "standard": 1.0, "slides": 1.6}[size.value], rel=0.05)
    for line in lines:
        xs, ys = list(line.get_xdata()), list(line.get_ydata())
        assert len(xs) == 4
        assert xs[0] == xs[1] and xs[2] == xs[3]
        assert ys[1] == ys[2]
        assert (ys[1] - ys[0]) / data_per_pt == pytest.approx(foot_pt, rel=0.02)
        assert (ys[2] - ys[3]) / data_per_pt == pytest.approx(foot_pt, rel=0.02)


def test_feet_leave_the_axis_and_bracket_heights_unchanged():
    flat = _brackets(PrismConfig())
    feet = _brackets(PrismConfig(bracket_feet=True))
    assert flat[0].axes.get_ylim() == feet[0].axes.get_ylim()
    assert sorted(line.get_ydata()[0] for line in flat) == sorted(
        line.get_ydata()[1] for line in feet
    )


def test_feet_are_saved_and_kept_in_export_snapshots(tmp_path):
    path = tmp_path / "settings.json"
    PrismConfig(bracket_feet=True).save(path)
    assert PrismConfig.load(path).bracket_feet is True
    assert PrismConfig.load(tmp_path / "missing.json").bracket_feet is False
    snapshot = _config_snapshot(PrismConfig(bracket_feet=True))
    assert _config_from_snapshot(snapshot).bracket_feet is True
