"""Tests for plot_engine module."""

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for CI

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats as sp_stats

from xstars.annotations import _format_p_scientific
from xstars.config import (
    AnnotationFormat,
    ChartType,
    ErrorBarType,
    ExperimentPreset,
    PrismConfig,
    QPCRErrorSpace,
)
from xstars.plot_engine import PlotEngine
from xstars.presets.qpcr import QPCRPreset, stats_input_frame
from xstars.stats_engine import StatsEngine


class TestBarScatter:
    def test_creates_figure(self, two_group_normal):
        engine = PlotEngine()
        fig = engine.plot(two_group_normal)
        assert fig is not None
        assert len(fig.axes) == 1
        plt.close(fig)

    def test_with_stats(self, two_group_normal):
        stats = StatsEngine().analyze(two_group_normal)
        engine = PlotEngine()
        fig = engine.plot(two_group_normal, stats)
        assert fig is not None
        plt.close(fig)

    def test_three_groups(self, three_group_normal):
        stats = StatsEngine().analyze(three_group_normal)
        engine = PlotEngine()
        fig = engine.plot(three_group_normal, stats)
        assert fig is not None
        plt.close(fig)


class TestQPCRBars:
    def test_geo_stats_derive_from_log_space(self):
        engine = PlotEngine(PrismConfig(experiment_preset=ExperimentPreset.QPCR))
        geo, lower, upper = engine._qpcr_geo_stats(pd.Series([1.0, 2.0, 4.0]))

        assert geo == pytest.approx(2.0)
        sem_log = np.std([0.0, 1.0, 2.0], ddof=1) / np.sqrt(3)
        assert lower == pytest.approx(geo - 2.0 ** (1.0 - sem_log))
        assert upper == pytest.approx(2.0 ** (1.0 + sem_log) - geo)
        assert upper > lower

    def test_qpcr_bar_uses_geometric_means_and_group_ticks(self):
        groups = ["Control", "siRNA", "OE"]
        df_wide = pd.DataFrame(
            {
                "Control": [1.0, 0.9, 1.1],
                "siRNA": [0.4, 0.5, 0.45],
                "OE": [2.8, 3.1, 2.9],
            }
        )
        config = PrismConfig(
            experiment_preset=ExperimentPreset.QPCR,
            show_points=False,
        )
        engine = PlotEngine(config)
        stats = StatsEngine(config).analyze(stats_input_frame(df_wide, QPCRPreset()))
        fig = engine.plot(df_wide, stats)
        ax = fig.axes[0]

        assert [tick.get_text() for tick in ax.get_xticklabels()] == groups
        assert len(ax.patches) == len(groups)
        from matplotlib.container import ErrorbarContainer
        from matplotlib.patches import Rectangle

        expected_heights = [
            float(2.0 ** np.log2(df_wide[g].to_numpy(dtype=float)).mean())
            for g in groups
        ]
        rectangles = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
        assert [patch.get_height() for patch in rectangles] == pytest.approx(
            expected_heights, abs=1e-9
        )
        segments = [
            segment
            for container in ax.containers if isinstance(container, ErrorbarContainer)
            for segment in container.lines[2][0].get_segments()
        ]
        assert len(segments) == len(groups)
        assert len(ax.texts) > 0
        plt.close(fig)

    def test_non_qpcr_uses_standard_bar_path(self, monkeypatch, two_group_normal):
        engine = PlotEngine(PrismConfig(experiment_preset=ExperimentPreset.WB))

        def fail_if_called(*_args, **_kwargs):
            pytest.fail("non-qPCR data must not use _qpcr_bars")

        monkeypatch.setattr(engine, "_qpcr_bars", fail_if_called)
        fig = engine.plot(two_group_normal)
        assert fig is not None
        plt.close(fig)

    def test_qpcr_linear_space_uses_arithmetic_means(self, monkeypatch):
        groups = ["Control", "siRNA"]
        df_wide = pd.DataFrame(
            {"Control": [1.0, 0.9, 1.1], "siRNA": [0.4, 0.5, 0.45]}
        )
        config = PrismConfig(
            experiment_preset=ExperimentPreset.QPCR,
            preset_qpcr_error_space=QPCRErrorSpace.LINEAR,
            show_points=False,
        )
        engine = PlotEngine(config)

        def fail_if_called(*_args, **_kwargs):
            pytest.fail("linear-space qPCR must not use _qpcr_bars")

        monkeypatch.setattr(engine, "_qpcr_bars", fail_if_called)
        fig = engine.plot(df_wide)
        ax = fig.axes[0]
        from matplotlib.patches import Rectangle

        rectangles = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
        assert [patch.get_height() for patch in rectangles] == pytest.approx(
            [df_wide[group].mean() for group in groups]
        )
        plt.close(fig)


class TestViolin:
    def test_creates_figure(self, two_group_normal):
        config = PrismConfig(chart_type=ChartType.VIOLIN)
        engine = PlotEngine(config)
        fig = engine.plot(two_group_normal)
        assert fig is not None
        plt.close(fig)


class TestLine:
    def test_creates_figure(self, three_group_normal):
        config = PrismConfig(chart_type=ChartType.LINE)
        engine = PlotEngine(config)
        fig = engine.plot(three_group_normal)
        assert fig is not None
        plt.close(fig)

    def test_qpcr_line_uses_geometric_means(self):
        groups = ["Control", "Treatment"]
        df_wide = pd.DataFrame(
            {
                "Control": [1.0, 2.0, 4.0],
                "Treatment": [0.5, 1.0, 2.0],
            }
        )
        config = PrismConfig(
            chart_type=ChartType.LINE,
            experiment_preset=ExperimentPreset.QPCR,
            show_points=False,
        )
        engine = PlotEngine(config)
        fig = engine.plot(df_wide)
        ax = fig.axes[0]

        from matplotlib.container import ErrorbarContainer

        errorbar = next(
            container
            for container in ax.containers
            if isinstance(container, ErrorbarContainer)
        )
        expected_means = [
            float(np.exp(np.mean(np.log(df_wide[group].to_numpy(dtype=float)))))
            for group in groups
        ]
        assert errorbar.lines[0].get_ydata() == pytest.approx(expected_means)

        segments = errorbar.lines[2][0].get_segments()
        for group, mean, segment in zip(groups, expected_means, segments, strict=True):
            log_values = np.log2(df_wide[group].to_numpy(dtype=float))
            sem_log = np.std(log_values, ddof=1) / np.sqrt(len(log_values))
            expected_endpoints = [
                2.0 ** (np.mean(log_values) - sem_log),
                2.0 ** (np.mean(log_values) + sem_log),
            ]
            assert segment[:, 1] == pytest.approx(expected_endpoints)

            lower = mean - segment[0, 1]
            upper = segment[1, 1] - mean
            assert lower != pytest.approx(upper)

        plt.close(fig)

    def test_qpcr_line_linear_space_uses_arithmetic_means(self):
        groups = ["Control", "Treatment"]
        df_wide = pd.DataFrame(
            {"Control": [1.0, 2.0, 4.0], "Treatment": [0.5, 1.0, 2.0]}
        )
        config = PrismConfig(
            chart_type=ChartType.LINE,
            experiment_preset=ExperimentPreset.QPCR,
            preset_qpcr_error_space=QPCRErrorSpace.LINEAR,
            show_points=False,
        )
        engine = PlotEngine(config)
        fig = engine.plot(df_wide)
        ax = fig.axes[0]

        from matplotlib.container import ErrorbarContainer

        errorbar = next(
            container
            for container in ax.containers
            if isinstance(container, ErrorbarContainer)
        )
        expected_means = [df_wide[group].mean() for group in groups]
        assert errorbar.lines[0].get_ydata() == pytest.approx(expected_means)

        segments = errorbar.lines[2][0].get_segments()
        for mean, segment in zip(expected_means, segments, strict=True):
            lower = mean - segment[0, 1]
            upper = segment[1, 1] - mean
            assert lower == pytest.approx(upper)

        plt.close(fig)


class TestErrorBars:
    @pytest.mark.parametrize("eb", list(ErrorBarType))
    def test_each_error_type(self, two_group_normal, eb):
        config = PrismConfig(error_bar=eb)
        engine = PlotEngine(config)
        fig = engine.plot(two_group_normal)
        assert fig is not None
        plt.close(fig)


    @staticmethod
    def _bar_halves(config, df):
        """Half-heights of the drawn error bars, in group order."""
        from matplotlib.container import ErrorbarContainer

        fig = PlotEngine(config).plot(df)
        ax = fig.axes[0]
        halves = {}
        for line in ax.get_lines():
            x, y = (np.asarray(v, dtype=float) for v in line.get_data())
            if np.nanmax(y) > np.nanmin(y):
                halves[round(float(np.nanmean(x)))] = (np.nanmax(y) - np.nanmin(y)) / 2
        for container in ax.containers:
            if isinstance(container, ErrorbarContainer):
                for segment in container.lines[2][0].get_segments():
                    halves[round(float(segment[0, 0]))] = (segment[1, 1] - segment[0, 1]) / 2
        plt.close(fig)
        return [halves[i] for i in range(len(df.columns))]

    @pytest.mark.parametrize("n", [3, 4, 6, 30])
    @pytest.mark.parametrize("eb", list(ErrorBarType))
    def test_bars_draw_the_stated_error(self, n, eb):
        """95% CI is the t interval, exactly as on line charts."""
        rng = np.random.default_rng(0)
        df = pd.DataFrame({c: rng.normal(m, 0.1 * m, n) for c, m in (("A", 1), ("B", 2))})
        sem = df.sem(ddof=1)
        expected = {
            ErrorBarType.SEM: sem,
            ErrorBarType.SD: df.std(ddof=1),
            ErrorBarType.CI95: sem * sp_stats.t.ppf(0.975, n - 1),
        }[eb]
        config = PrismConfig(error_bar=eb)
        np.testing.assert_allclose(self._bar_halves(config, df), expected)
        np.testing.assert_allclose(
            [PlotEngine(config)._error_value(df[c]) for c in df], expected
        )

    def test_unequal_group_sizes_use_their_own_n(self):
        df = pd.DataFrame({"A": [1.0, 1.2, 0.9, np.nan, np.nan], "B": [2.0, 2.2, 1.9, 2.1, 2.4]})
        expected = [df[c].sem(ddof=1) * sp_stats.t.ppf(0.975, df[c].count() - 1) for c in df]
        config = PrismConfig(error_bar=ErrorBarType.CI95)
        np.testing.assert_allclose(self._bar_halves(config, df), expected)

    def test_redrawing_gives_the_same_interval(self):
        df = pd.DataFrame({"A": [1.0, 1.2, 0.9], "B": [2.0, 2.2, 1.9]})
        config = PrismConfig(error_bar=ErrorBarType.CI95)
        assert self._bar_halves(config, df) == self._bar_halves(config, df)

    def test_linear_qpcr_bars_use_the_t_interval(self):
        df = pd.DataFrame({"A": [1.0, 1.2, 0.9], "B": [2.0, 2.6, 1.7]})
        config = PrismConfig(
            error_bar=ErrorBarType.CI95,
            experiment_preset=ExperimentPreset.QPCR,
            preset_qpcr_error_space=QPCRErrorSpace.LINEAR,
        )
        expected = df.sem(ddof=1) * sp_stats.t.ppf(0.975, 2)
        np.testing.assert_allclose(self._bar_halves(config, df), expected)


class TestOptions:
    def test_no_points(self, two_group_normal):
        config = PrismConfig(show_points=False)
        engine = PlotEngine(config)
        fig = engine.plot(two_group_normal)
        assert fig is not None
        plt.close(fig)

    def test_custom_labels(self, two_group_normal):
        config = PrismConfig(y_label="Expression Level", title="My Experiment")
        engine = PlotEngine(config)
        fig = engine.plot(two_group_normal)
        ax = fig.axes[0]
        assert ax.get_ylabel() == "Expression Level"
        assert ax.get_title() == "My Experiment"
        plt.close(fig)


class TestAnnotationFormat:
    def test_scientific_annotation(self, two_group_normal):
        config = PrismConfig(annotation_format=AnnotationFormat.SCIENTIFIC)
        stats = StatsEngine(config).analyze(two_group_normal)
        engine = PlotEngine(config)
        fig = engine.plot(two_group_normal, stats)
        # Should not raise; bracket text should contain "p"
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert any("p" in t for t in texts), (
            f"Expected scientific p-value text, got {texts}"
        )
        plt.close(fig)

    def test_stars_annotation(self, two_group_normal):
        config = PrismConfig(annotation_format=AnnotationFormat.STARS)
        stats = StatsEngine(config).analyze(two_group_normal)
        engine = PlotEngine(config)
        fig = engine.plot(two_group_normal, stats)
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        # Stars format should have * characters
        assert any("*" in t for t in texts), f"Expected star text, got {texts}"
        plt.close(fig)


class TestFormatPScientific:
    def test_very_small(self):
        assert _format_p_scientific(0.00001) == "p<0.0001"

    def test_normal_value(self):
        result = _format_p_scientific(0.0123)
        assert result.startswith("p=")
        assert "e" in result


class TestConfigDefaults:
    def test_annotation_format_default(self):
        cfg = PrismConfig()
        assert cfg.annotation_format == AnnotationFormat.STARS

    def test_control_group_default(self):
        cfg = PrismConfig()
        assert cfg.control_group is None
