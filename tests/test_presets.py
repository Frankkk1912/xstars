"""Tests for experiment presets (WB, qPCR, CCK-8)."""

from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from xstars.config import (
    ChartType,
    ComparisonMode,
    DoseAxisScale,
    DoseFigure,
    ExperimentPreset,
    FitMethod,
    LookVersion,
    PrismConfig,
    StatsMethod,
    ViabilityReadout,
)
from xstars.presets import _REGISTRY, BasePreset, get_preset
from xstars.presets.cck8 import CCK8FitInfo, CCK8Options, CCK8Preset, CCK8Result
from xstars.presets.qpcr import (
    PROCESSED_DATA_SUFFIX,
    PVALUE_LABEL,
    QPCROptions,
    QPCRPreset,
    qpcr_stats_table,
    stats_input_frame,
    stats_input_frame_for_config,
)
from xstars.presets.wb import WBOptions, WBPreset


def _plain(text: str) -> str:
    """Figure text with the IC50 subscript written out."""
    return text.replace(r"IC$_\mathregular{50}$", "IC50")

# ── Registry tests ──────────────────────────────────────────────────────


class TestRegistry:
    def test_get_preset_none(self):
        assert get_preset(ExperimentPreset.NONE) is None

    def test_get_preset_wb(self):
        p = get_preset(ExperimentPreset.WB)
        assert isinstance(p, WBPreset)

    def test_get_preset_qpcr(self):
        p = get_preset(ExperimentPreset.QPCR)
        assert isinstance(p, QPCRPreset)

    def test_get_preset_cck8(self):
        p = get_preset(ExperimentPreset.CCK8)
        assert isinstance(p, CCK8Preset)

    def test_all_registered_presets_are_base(self):
        for key, preset in _REGISTRY.items():
            assert isinstance(preset, BasePreset)


# ── WB Preset ───────────────────────────────────────────────────────────


class TestWBPreset:
    @pytest.fixture
    def wb_data(self):
        """Simple WB intensity data: 3 groups, 5 replicates each."""
        rng = np.random.default_rng(42)
        return pd.DataFrame(
            {
                "Control": rng.uniform(1000, 2000, size=5),
                "Treatment_A": rng.uniform(2000, 4000, size=5),
                "Treatment_B": rng.uniform(500, 1500, size=5),
            }
        )

    @pytest.fixture
    def wb_ref_data(self):
        """WB data: top 3 rows = target protein, bottom 3 rows = reference (GAPDH)."""
        return pd.DataFrame(
            {
                "Control": [1000, 1200, 900, 500, 600, 450],
                "Treatment": [2000, 2400, 1800, 500, 600, 450],
            }
        )

    @pytest.fixture
    def wb_labeled_single(self):
        """Labeled WB data: 1 target + 1 reference, 3 replicates."""
        labels = pd.Series(
            ["Target-A", "Target-A", "Target-A", "GAPDH", "GAPDH", "GAPDH"]
        )
        df = pd.DataFrame(
            {
                "Control": [1000, 1200, 900, 500, 600, 450],
                "Treatment": [2000, 2400, 1800, 500, 600, 450],
            }
        )
        return labels, df

    @pytest.fixture
    def wb_labeled_multi(self):
        """Labeled WB data: 2 targets + 1 reference, 3 replicates each."""
        labels = pd.Series(
            [
                "Target-A",
                "Target-A",
                "Target-A",
                "Target-B",
                "Target-B",
                "Target-B",
                "GAPDH",
                "GAPDH",
                "GAPDH",
            ]
        )
        df = pd.DataFrame(
            {
                "Control": [1000, 1200, 900, 800, 900, 750, 500, 600, 450],
                "Treatment": [2000, 2400, 1800, 400, 350, 380, 500, 600, 450],
            }
        )
        return labels, df

    def test_basic_normalization(self, wb_data):
        preset = WBPreset()
        opts = WBOptions(control_group="Control")
        result = preset.transform(wb_data, opts)

        # Control mean should be ~1.0
        assert abs(result["Control"].mean() - 1.0) < 1e-10

        # All columns should be normalized
        assert result.shape == wb_data.shape

    def test_reference_mode(self, wb_ref_data):
        """Legacy top/bottom split still works via transform()."""
        preset = WBPreset()
        opts = WBOptions(control_group="Control", has_reference=True)
        result = preset.transform(wb_ref_data, opts)

        # Should have 3 rows (6 rows split: top 3 target / bottom 3 reference)
        assert result.shape[0] == 3

        # Control mean should be ~1.0
        assert abs(result["Control"].mean() - 1.0) < 1e-10

        # Treatment has higher target/ref ratio → fold > 1
        assert result["Treatment"].mean() > 1.0

    def test_transform_labeled_single_target(self, wb_labeled_single):
        labels, df = wb_labeled_single
        preset = WBPreset()
        opts = WBOptions(control_group="Control")
        results = preset.transform_labeled(labels, df, opts)

        assert len(results) == 1
        name, fold_df = results[0]
        assert name == "Target-A"
        assert fold_df.shape[0] == 3

        # Control mean should be ≈ 1.0
        assert abs(fold_df["Control"].mean() - 1.0) < 1e-10

        # Treatment has higher target/ref ratio → fold > 1
        assert fold_df["Treatment"].mean() > 1.0

    def test_transform_labeled_multi_target(self, wb_labeled_multi):
        labels, df = wb_labeled_multi
        preset = WBPreset()
        opts = WBOptions(control_group="Control")
        results = preset.transform_labeled(labels, df, opts)

        assert len(results) == 2
        names = [r[0] for r in results]
        assert names == ["Target-A", "Target-B"]

        # Both targets: control mean ≈ 1.0
        for _, fold_df in results:
            assert abs(fold_df["Control"].mean() - 1.0) < 1e-10

        # Target-A treatment > 1 (upregulated)
        assert results[0][1]["Treatment"].mean() > 1.0
        # Target-B treatment < 1 (downregulated)
        assert results[1][1]["Treatment"].mean() < 1.0

    def test_transform_labeled_custom_reference(self, wb_labeled_multi):
        labels, df = wb_labeled_multi
        preset = WBPreset()
        # Use Target-B as reference instead of default (GAPDH)
        opts = WBOptions(control_group="Control", reference_protein="Target-B")
        results = preset.transform_labeled(labels, df, opts)

        # Should have 2 targets: Target-A and GAPDH (Target-B is now reference)
        assert len(results) == 2
        names = [r[0] for r in results]
        assert "Target-A" in names
        assert "GAPDH" in names
        assert "Target-B" not in names

        for _, fold_df in results:
            assert abs(fold_df["Control"].mean() - 1.0) < 1e-10

    def test_default_control_is_first_column(self, wb_data):
        preset = WBPreset()
        opts = WBOptions()
        result = preset.transform(wb_data, opts)
        assert abs(result["Control"].mean() - 1.0) < 1e-10

    def test_validation_missing_control(self, wb_data):
        preset = WBPreset()
        opts = WBOptions(control_group="NonExistent")
        with pytest.raises(ValueError, match="not found"):
            preset.transform(wb_data, opts)

    def test_validation_odd_rows_reference_mode(self):
        df = pd.DataFrame(
            {
                "Control": [1.0, 2.0, 3.0],
                "Treatment": [4.0, 5.0, 6.0],
            }
        )
        preset = WBPreset()
        opts = WBOptions(has_reference=True)
        with pytest.raises(ValueError, match="even number"):
            preset.transform(df, opts)


# ── qPCR Preset ─────────────────────────────────────────────────────────


class TestQPCRPreset:
    @pytest.fixture
    def delta_ct_data(self):
        """Pre-computed ΔCt values."""
        rng = np.random.default_rng(42)
        return pd.DataFrame(
            {
                "Control": rng.normal(5.0, 0.5, size=6),
                "KD": rng.normal(8.0, 0.5, size=6),
                "OE": rng.normal(2.0, 0.5, size=6),
            }
        )

    @pytest.fixture
    def raw_ct_data(self):
        """Raw Ct: top 3 rows = target, bottom 3 = reference."""
        return pd.DataFrame(
            {
                "Control": [25.0, 26.0, 24.5, 20.0, 20.5, 19.5],
                "Treatment": [28.0, 29.0, 27.5, 20.0, 20.5, 19.5],
            }
        )

    def test_delta_ct_mode(self, delta_ct_data):
        preset = QPCRPreset()
        opts = QPCROptions(control_group="Control", input_format="delta_ct")
        result = preset.transform(delta_ct_data, opts)

        # Control should be ~1.0 (2^0 = 1)
        assert abs(result["Control"].mean() - 1.0) < 0.5

        # KD has higher ΔCt → lower expression → fold < 1
        assert result["KD"].mean() < 1.0

        # OE has lower ΔCt → higher expression → fold > 1
        assert result["OE"].mean() > 1.0

    def test_raw_ct_mode(self, raw_ct_data):
        preset = QPCRPreset()
        opts = QPCROptions(control_group="Control", input_format="raw_ct")
        result = preset.transform(raw_ct_data, opts)

        # Should have 3 rows (from 6 split in half)
        assert result.shape[0] == 3

        # Control should be ~1.0
        assert abs(result["Control"].mean() - 1.0) < 0.5

    def test_validation_missing_control(self, delta_ct_data):
        preset = QPCRPreset()
        opts = QPCROptions(control_group="NonExistent")
        with pytest.raises(ValueError, match="not found"):
            preset.transform(delta_ct_data, opts)

    def test_validation_odd_rows_raw_ct(self):
        df = pd.DataFrame(
            {
                "Control": [1.0, 2.0, 3.0],
                "Treatment": [4.0, 5.0, 6.0],
            }
        )
        preset = QPCRPreset()
        opts = QPCROptions(input_format="raw_ct")
        with pytest.raises(ValueError, match="even number"):
            preset.transform(df, opts)

    def test_validation_unknown_format(self, delta_ct_data):
        preset = QPCRPreset()
        opts = QPCROptions(input_format="unknown")
        with pytest.raises(ValueError, match="Unknown input_format"):
            preset.transform(delta_ct_data, opts)

    # ── Labeled mode tests ──

    @pytest.fixture
    def qpcr_labeled_single(self):
        """Labeled qPCR data: 1 target gene + 1 reference, 3 replicates."""
        labels = pd.Series(["Gene-A", "Gene-A", "Gene-A", "GAPDH", "GAPDH", "GAPDH"])
        df = pd.DataFrame(
            {
                "Control": [25.0, 25.5, 25.2, 18.0, 18.2, 17.8],
                "Treatment": [22.0, 22.3, 21.9, 18.0, 18.2, 17.8],
            }
        )
        return labels, df

    @pytest.fixture
    def qpcr_labeled_multi(self):
        """Labeled qPCR data: 2 target genes + 1 reference, 3 replicates each."""
        labels = pd.Series(
            [
                "Gene-A",
                "Gene-A",
                "Gene-A",
                "Gene-B",
                "Gene-B",
                "Gene-B",
                "GAPDH",
                "GAPDH",
                "GAPDH",
            ]
        )
        df = pd.DataFrame(
            {
                "Control": [25.0, 25.5, 25.2, 28.0, 28.2, 27.8, 18.0, 18.2, 17.8],
                "Treatment": [22.0, 22.3, 21.9, 30.0, 30.5, 30.2, 18.0, 18.2, 17.8],
            }
        )
        return labels, df

    def test_transform_labeled_single_gene(self, qpcr_labeled_single):
        labels, df = qpcr_labeled_single
        preset = QPCRPreset()
        opts = QPCROptions(control_group="Control")
        results = preset.transform_labeled(labels, df, opts)

        assert len(results) == 1
        name, fold_df = results[0]
        assert name == "Gene-A"
        assert fold_df.shape[0] == 3

        # Control should be ~1.0
        assert abs(fold_df["Control"].mean() - 1.0) < 0.5

        # Treatment has lower Ct → higher expression → fold > 1
        assert fold_df["Treatment"].mean() > 1.0

    def test_transform_labeled_multi_gene(self, qpcr_labeled_multi):
        labels, df = qpcr_labeled_multi
        preset = QPCRPreset()
        opts = QPCROptions(control_group="Control")
        results = preset.transform_labeled(labels, df, opts)

        assert len(results) == 2
        names = [r[0] for r in results]
        assert names == ["Gene-A", "Gene-B"]

        # Both genes: control mean ≈ 1.0
        for _, fold_df in results:
            assert abs(fold_df["Control"].mean() - 1.0) < 0.5

        # Gene-A: treatment Ct lower than control → upregulated (fold > 1)
        assert results[0][1]["Treatment"].mean() > 1.0
        # Gene-B: treatment Ct higher than control → downregulated (fold < 1)
        assert results[1][1]["Treatment"].mean() < 1.0

    def test_transform_labeled_custom_reference(self, qpcr_labeled_multi):
        labels, df = qpcr_labeled_multi
        preset = QPCRPreset()
        # Use Gene-B as reference instead of default (GAPDH)
        opts = QPCROptions(control_group="Control", reference_gene="Gene-B")
        results = preset.transform_labeled(labels, df, opts)

        assert len(results) == 2
        names = [r[0] for r in results]
        assert "Gene-A" in names
        assert "GAPDH" in names
        assert "Gene-B" not in names

        for _, fold_df in results:
            assert abs(fold_df["Control"].mean() - 1.0) < 0.5

    def test_transform_labeled_missing_reference(self):
        labels = pd.Series(["Gene-A", "Gene-A", "GAPDH", "GAPDH"])
        df = pd.DataFrame({"Control": [25, 26, 18, 19], "Treatment": [22, 23, 18, 19]})
        preset = QPCRPreset()
        opts = QPCROptions(control_group="Control", reference_gene="NonExistent")
        with pytest.raises(ValueError, match="not found in label column"):
            preset.transform_labeled(labels, df, opts)

    def test_transform_labeled_mismatched_replicates(self):
        labels = pd.Series(["Gene-A", "Gene-A", "Gene-A", "GAPDH", "GAPDH"])
        df = pd.DataFrame(
            {"Control": [25, 26, 27, 18, 19], "Treatment": [22, 23, 24, 18, 19]}
        )
        preset = QPCRPreset()
        opts = QPCROptions(control_group="Control")
        with pytest.raises(ValueError, match="replicates"):
            preset.transform_labeled(labels, df, opts)


# ── CCK-8 Preset ────────────────────────────────────────────────────────


class TestCCK8Preset:
    @pytest.fixture
    def cck8_data(self):
        """OD readings: Blank, Control, and 4 dose columns."""
        rng = np.random.default_rng(42)
        return pd.DataFrame(
            {
                "Blank": rng.normal(0.1, 0.02, size=6),
                "Control": rng.normal(1.5, 0.1, size=6),
                "Dose_1": rng.normal(1.4, 0.1, size=6),
                "Dose_2": rng.normal(1.0, 0.1, size=6),
                "Dose_3": rng.normal(0.6, 0.1, size=6),
                "Dose_4": rng.normal(0.2, 0.1, size=6),
            }
        )

    def test_viability_calculation(self, cck8_data):
        preset = CCK8Preset()
        opts = CCK8Options(
            control_group="Control",
            blank_group="Blank",
            fit_ic50=False,
        )
        result = preset.transform(cck8_data, opts)

        # Blank excluded, Control kept as 100% reference
        assert "Blank" not in result.columns
        assert "Control" in result.columns

        # Control viability should be ~100%
        assert abs(result["Control"].mean() - 100.0) < 5.0

        # Dose_1 viability should be close to 100%
        assert result["Dose_1"].mean() > 80

        # Dose_4 viability should be much lower
        assert result["Dose_4"].mean() < result["Dose_1"].mean()

    def test_viability_without_blank(self, cck8_data):
        preset = CCK8Preset()
        opts = CCK8Options(
            control_group="Control",
            blank_group="",
            fit_ic50=False,
        )
        result = preset.transform(cck8_data, opts)
        # Without blank_group set, all columns kept (including Blank as a regular column)
        assert "Control" in result.columns
        assert abs(result["Control"].mean() - 100.0) < 5.0
        assert len(result.columns) == 6  # all original columns

    def test_ic50_fitting(self, cck8_data):
        preset = CCK8Preset()
        concentrations = [0.1, 1.0, 10.0, 100.0]
        opts = CCK8Options(
            control_group="Control",
            blank_group="Blank",
            concentrations=concentrations,
            fit_ic50=True,
        )
        result = preset.transform(cck8_data, opts)

        assert preset.last_result is not None
        assert preset.last_result.ic50 is not None
        assert preset.last_result.ic50 > 0
        assert preset.last_result.fit_params is not None
        assert "method" in preset.last_result.fit_params

    def test_ic50_three_pl(self, cck8_data):
        preset = CCK8Preset()
        concentrations = [0.1, 1.0, 10.0, 100.0]
        opts = CCK8Options(
            control_group="Control",
            blank_group="Blank",
            concentrations=concentrations,
            fit_ic50=True,
            fit_method="three_pl",
        )
        preset.transform(cck8_data, opts)

        assert preset.last_result is not None
        assert preset.last_result.ic50 is not None
        assert preset.last_result.ic50 > 0
        assert preset.last_result.fit_params is not None
        assert preset.last_result.fit_params["method"] == "three_pl"
        assert preset.last_result.fit_params["top"] == 100.0

    def test_ic50_log_linear(self, cck8_data):
        preset = CCK8Preset()
        concentrations = [0.1, 1.0, 10.0, 100.0]
        opts = CCK8Options(
            control_group="Control",
            blank_group="Blank",
            concentrations=concentrations,
            fit_ic50=True,
            fit_method="log_linear",
        )
        preset.transform(cck8_data, opts)

        assert preset.last_result is not None
        assert preset.last_result.ic50 is not None
        assert preset.last_result.ic50 > 0
        assert preset.last_result.fit_params is not None
        assert preset.last_result.fit_params["method"] == "log_linear"

    def test_validation_missing_control(self, cck8_data):
        preset = CCK8Preset()
        opts = CCK8Options(control_group="NonExistent")
        with pytest.raises(ValueError, match="not found"):
            preset.transform(cck8_data, opts)

    def test_validation_missing_blank(self, cck8_data):
        preset = CCK8Preset()
        opts = CCK8Options(blank_group="NonExistent")
        with pytest.raises(ValueError, match="not found"):
            preset.transform(cck8_data, opts)

    def test_last_result_dataclass(self, cck8_data):
        preset = CCK8Preset()
        opts = CCK8Options(
            control_group="Control",
            blank_group="Blank",
            fit_ic50=False,
        )
        preset.transform(cck8_data, opts)
        assert isinstance(preset.last_result, CCK8Result)
        assert isinstance(preset.last_result.viability_df, pd.DataFrame)


class TestViabilityInhibition:
    """Explicit figure, header doses, readout and the IC50 definition."""

    CONC = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

    @staticmethod
    def _frame(curve, conc=CONC):
        """Wells at ±1 % around *curve*; control at 100 %."""
        data = {"Control": [99.0, 100.0, 101.0]}
        for value, dose in zip(curve, conc, strict=True):
            data[f"{dose:g} µM"] = [value - 1, value, value + 1]
        return pd.DataFrame(data)

    def _curve(self, bottom, midpoint):
        return [bottom + (100 - bottom) / (1 + c / midpoint) for c in self.CONC]

    def _analyze(self, df, **overrides):
        from xstars.application.analysis import analyze_dataframe

        config = PrismConfig(
            experiment_preset=ExperimentPreset.CCK8,
            preset_control_group="Control",
            **overrides,
        )
        result = analyze_dataframe(df, config)
        return result, result.render_config

    def _fit_rows(self, result, config):
        from xstars.application.analysis import build_analysis_writeback_plan

        plan = build_analysis_writeback_plan(
            result, start_row=1, start_column=1, image_name="p",
            include_processed_data=False,
        )
        return [
            {row[0]: row[1] for row in table.values}
            for table in plan.tables
            if table.values[0][0] == "Curve fit"
        ]

    def test_default_is_group_comparison_without_fit(self):
        result, config = self._analyze(self._frame(self._curve(0, 3)))
        assert config.ic50_fit_info is None
        assert result.preset.last_result.fit_params is None
        assert self._fit_rows(result, config) == []

    @pytest.mark.parametrize("chart", list(ChartType))
    def test_group_comparison_keeps_chart_types_with_ic50(self, chart):
        result, config = self._analyze(
            self._frame(self._curve(0, 3)), chart_type=chart, preset_fit_ic50=True
        )
        ax = result.figure.axes[0]
        assert config.ic50_fit_info is None
        assert [t.get_text() for t in ax.get_xticklabels()][0] == "Control"
        (rows,) = self._fit_rows(result, config)
        assert rows["IC50 (µM)"] == pytest.approx(3.0, rel=0.05)
        assert rows["Fit method"] == "3PL (top = 100)"

    @pytest.mark.parametrize("show", [True, False])
    def test_dose_curve_marks_ic50_only_when_asked(self, show):
        result, config = self._analyze(
            self._frame(self._curve(0, 3)),
            preset_dose_figure=DoseFigure.DOSE_RESPONSE, preset_fit_ic50=show,
        )
        ax = result.figure.axes[0]
        assert ax.get_xlabel() == "Concentration (µM)"
        assert any("IC50" in _plain(t.get_text()) for t in ax.texts) is show
        (rows,) = self._fit_rows(result, config)
        assert ("IC50 (µM)" in rows) is show
        assert rows["Fit method"] == "3PL (top = 100)"
        assert rows["Bottom (%)"] == pytest.approx(0, abs=3)
        assert rows["Top (%)"] == 100
        assert rows["Hill slope"] == pytest.approx(1, abs=0.1)

    def test_both_figures_are_drawn_and_placed_without_overlap(self):
        from xstars.application.analysis import build_analysis_writeback_plan
        from xstars.application.contracts import parse_cell

        result, config = self._analyze(
            self._frame(self._curve(0, 3)), chart_type=ChartType.VIOLIN,
            preset_fit_ic50=True, preset_dose_figure=DoseFigure.BOTH,
        )
        plan = build_analysis_writeback_plan(
            result, start_row=1, start_column=1, image_name="groups",
            include_processed_data=True, curve_image_name="curve",
        )
        assert [image.name for image in plan.images] == ["groups", "curve"]
        groups, curve = (result.figure_sources[i.source_key] for i in plan.images)
        assert [t.get_text() for t in groups.axes[0].get_xticklabels()][0] == "Control"
        assert not any("IC50" in _plain(t.get_text()) for t in groups.axes[0].texts)
        assert curve.axes[0].get_xlabel() == "Concentration (µM)"
        assert any("IC50" in _plain(t.get_text()) for t in curve.axes[0].texts)
        first, second = (parse_cell(i.anchor_cell)[0] for i in plan.images)
        assert (second - first) * 15 >= groups.get_size_inches()[1] * 72
        # Each picture must rebuild as itself.
        assert config.ic50_fit_info is None
        (curve_config,) = result.extra_render_configs.values()
        assert curve_config.ic50_fit_info is not None

    def test_both_figures_are_exported(self, tmp_path):
        self._analyze(
            self._frame(self._curve(0, 3)), preset_dose_figure=DoseFigure.BOTH,
            export_path=str(tmp_path / "fig.png"),
        )
        assert sorted(p.name for p in tmp_path.iterdir()) == ["fig.png", "fig_2.png"]

    @staticmethod
    def _wells(n):
        rng = np.random.default_rng(3)
        means = {"Control": 100, "0.1 µM": 95, "1 µM": 70, "10 µM": 40, "100 µM": 12}
        return pd.DataFrame({k: rng.normal(m, 4, n) for k, m in means.items()})

    @staticmethod
    def _hollow(ax):
        """Wells drawn as rings: no fill, or filled with the plot background."""
        background = np.array(ax.get_facecolor())
        return [c for c in ax.collections
                if len(c.get_offsets()) > 1
                and all(np.allclose(face, background) for face in c.get_facecolors())]

    @pytest.mark.parametrize("show", [True, False])
    def test_curve_wells_are_hollow_and_follow_show_points(self, show):
        result, _ = self._analyze(
            self._wells(6), preset_dose_figure=DoseFigure.DOSE_RESPONSE,
            show_points=show,
        )
        wells = self._hollow(result.figure.axes[0])
        assert len(wells) == (4 if show else 0)
        for collection, column in zip(wells, result.transformed_data.columns[1:], strict=False):
            np.testing.assert_allclose(
                collection.get_offsets()[:, 1], result.transformed_data[column]
            )

    def test_curve_error_bars_are_drawn_over_the_means(self):
        result, _ = self._analyze(
            self._wells(6), preset_dose_figure=DoseFigure.DOSE_RESPONSE,
        )
        ax = result.figure.axes[0]
        (container,) = ax.containers
        error_z = container.lines[2][0].get_zorder()
        means_z = max(line.get_zorder() for line in ax.lines if line.get_marker() == "o")
        assert error_z > means_z

    @pytest.mark.parametrize("scale", [DoseAxisScale.LOG, DoseAxisScale.LINEAR])
    def test_box_plot_replaces_error_bars_and_explains_itself(self, scale):
        def draw(box):
            result, _ = self._analyze(
                self._wells(6), preset_dose_figure=DoseFigure.DOSE_RESPONSE,
                preset_dose_box=box, preset_dose_axis_scale=scale,
            )
            return result.figure.axes[0]

        ax = draw(False)
        assert ax.get_legend() is None
        assert ax.containers[0].has_yerr
        ax = draw(True)
        assert not ax.containers[0].has_yerr
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert sorted(labels) == ["3PL fit", "Mean", "Median, IQR"]
        # Boxes and whiskers (not the wells, which are positioned by offsets) in
        # data coordinates. get_datalim() differs between matplotlib versions.
        shapes = [c for c in ax.collections if len(c.get_offsets()) <= 1]
        assert len(shapes) == 8  # box and whiskers at four doses; medians are lines
        assert min(p.vertices[:, 0].min() for c in shapes for p in c.get_paths()) > 0

    @pytest.mark.parametrize("figure", [DoseFigure.DOSE_RESPONSE, DoseFigure.BOTH])
    def test_box_plot_needs_enough_wells(self, figure):
        with pytest.raises(ValueError, match="at least 5 wells.*smallest dose has 4"):
            self._analyze(
                self._wells(4), preset_dose_figure=figure, preset_dose_box=True
            )

    def test_box_plot_is_ignored_without_a_curve(self):
        result, _ = self._analyze(self._wells(4), preset_dose_box=True)
        assert result.preset.last_result.fit_params is None

    def test_old_curves_keep_their_filled_points(self):
        from xstars.plot_engine import PlotEngine

        old = CCK8FitInfo(
            concentrations=[0.1, 1, 10, 100],
            fit_params={"method": "three_pl", "bottom": 0.0, "ic50": 5.0, "hill": 0.8},
            dose_col_names=["0.1 µM", "1 µM", "10 µM", "100 µM"],
        )
        # Curves this old were saved before 1.6, so they redraw with the 1.5 look.
        ax = PlotEngine(
            PrismConfig(ic50_fit_info=old, show_points=False, look_version=LookVersion.V1_5)
        ).plot(self._wells(6)).axes[0]
        assert self._hollow(ax) == []
        assert sum(len(c.get_offsets()) == 6 for c in ax.collections) == 4

    def test_inhibition_plateaus_follow_the_plotted_scale(self):
        result, config = self._analyze(
            self._frame(self._curve(40, 3)),
            preset_dose_figure=DoseFigure.DOSE_RESPONSE,
            preset_readout=ViabilityReadout.INHIBITION,
        )
        (rows,) = self._fit_rows(result, config)
        assert rows["Fit method"] == "3PL (bottom = 0)"
        assert rows["Bottom (%)"] == 0
        assert rows["Top (%)"] == pytest.approx(60, abs=2)

    @pytest.mark.parametrize("readout", list(ViabilityReadout))
    def test_processed_data_title_names_the_readout(self, readout):
        from xstars.application.analysis import build_analysis_writeback_plan

        result, _config = self._analyze(
            self._frame(self._curve(0, 3)), preset_readout=readout
        )
        plan = build_analysis_writeback_plan(
            result, start_row=1, start_column=1, image_name="p",
            include_processed_data=True,
        )
        title = f"Processed Data ({readout.value.capitalize()} %; Control: Control; Blank: none)"
        assert [[title]] in [table.values for table in plan.tables]

    @pytest.mark.parametrize(("control", "blank", "names"), [
        ("Control", "", ("Control", "none")),
        ("0.1 µM", "Control", ("0.1 µM", "Control")),
        ("", "", ("Control", "none")),  # nothing chosen: the first column
    ])
    def test_result_tables_name_control_and_blank(self, control, blank, names):
        from xstars.application.analysis import (
            analyze_dataframe,
            build_analysis_writeback_plan,
        )

        config = PrismConfig(
            experiment_preset=ExperimentPreset.CCK8, preset_control_group=control,
            preset_blank_group=blank, preset_fit_ic50=True,
            preset_fit_method=FitMethod.LOG_LINEAR,
        )
        df = self._frame(self._curve(0, 3))
        if blank:
            df[blank] = [4.0, 5.0, 6.0]
        result = analyze_dataframe(df, config)
        plan = build_analysis_writeback_plan(
            result, start_row=1, start_column=1, image_name="p",
            include_processed_data=True,
        )
        (rows,) = self._fit_rows(result, config)
        assert (rows["Control"], rows["Blank"]) == names
        titles = [t.values[0][0] for t in plan.tables if len(t.values) == 1]
        assert titles == [
            f"Processed Data (Viability %; Control: {names[0]}; Blank: {names[1]})"
        ]

    def test_ic50_written_when_stats_table_is_off(self):
        result, config = self._analyze(
            self._frame(self._curve(0, 3)), preset_fit_ic50=True, output_stats=False
        )
        assert len(self._fit_rows(result, config)) == 1

    def test_inhibition_mirrors_viability_and_keeps_ic50_and_p_values(self):
        df = self._frame(self._curve(0, 3))
        via, _ = self._analyze(df, preset_fit_ic50=True)
        via_ic50 = via.preset.last_result.ic50
        inh, config = self._analyze(
            df, preset_fit_ic50=True, preset_readout=ViabilityReadout.INHIBITION,
            preset_dose_figure=DoseFigure.DOSE_RESPONSE,
        )
        pd.testing.assert_frame_equal(inh.transformed_data, 100 - via.transformed_data)
        assert config.y_label == "Inhibition (%)"
        assert inh.preset.last_result.ic50 == pytest.approx(via_ic50)
        np.testing.assert_allclose(
            [c.p_value for c in inh.stats_result.pairs],
            [c.p_value for c in via.stats_result.pairs],
            rtol=1e-6, atol=1e-9,
        )
        fit = next(x for x in inh.figure.axes[0].get_lines() if x.get_label() == "3PL fit")
        assert fit.get_ydata()[-1] > fit.get_ydata()[0]

    @pytest.mark.parametrize("method", ["three_pl", "log_linear"])
    def test_ic50_is_where_the_curve_crosses_50_percent(self, method):
        """A 40 % plateau: midpoint 3 µM, but 50 % viability is at 15 µM."""
        preset = CCK8Preset()
        preset.transform(
            self._frame(self._curve(40, 3)),
            CCK8Options(control_group="Control", fit_ic50=True, fit_method=method),
        )
        assert preset.last_result.ic50 == pytest.approx(15.0, rel=0.15)
        assert preset.last_result.ic50_text

    def test_curve_midpoint_is_reported_as_the_relative_ic50(self):
        """Prism's usual equation reports the midpoint; XSTARS shows both."""
        result, config = self._analyze(
            self._frame(self._curve(40, 3)), preset_fit_ic50=True,
            preset_fit_method=FitMethod.THREE_PL,
        )
        (rows,) = self._fit_rows(result, config)
        assert rows["IC50 (µM)"] == pytest.approx(15.0, rel=0.15)
        assert rows["Relative IC50 (midpoint) (µM)"] == pytest.approx(3.0, rel=0.1)
        low, high = (float(v) for v in rows["Relative IC50 95% CI (µM)"].split(" – "))
        assert low < rows["Relative IC50 (midpoint) (µM)"] < high

    def test_confidence_interval_is_the_profile_likelihood_one(self):
        """Each end is where the best fit with log IC50 held there reaches
        SS * (1 + F(0.95; 1, df) / df), as in GraphPad Prism's default."""
        from scipy import stats as st
        from scipy.optimize import curve_fit

        from xstars.presets.cck8 import _absolute_fit

        preset = CCK8Preset()
        df = self._frame(self._curve(30, 3))
        preset.transform(df, CCK8Options(control_group="Control", fit_ic50=True,
                                         fit_method="three_pl"))
        result = preset.last_result
        log_x = np.repeat(np.log10(self.CONC), 3)
        y = df.drop(columns="Control").to_numpy().T.ravel()
        bottom = result.fit_params["bottom"]
        hill = result.fit_params["hill"]
        best = float(((y - _absolute_fit(log_x, bottom, np.log10(result.ic50), hill)) ** 2).sum())
        dof = len(y) - 3
        limit = best * (1 + st.f.ppf(0.95, 1, dof) / dof)
        for end in result.ic50_95ci:
            def fixed(x, b, h, end=end):
                return _absolute_fit(x, b, np.log10(end), h)
            (b, h), _ = curve_fit(fixed, log_x, y, p0=[bottom, hill])
            assert float(((y - fixed(log_x, b, h)) ** 2).sum()) == pytest.approx(limit, rel=1e-6)

    def test_confidence_interval_end_the_data_do_not_determine(self):
        """A steep fall between 3 and 10 µM: held below 3 µM, the curve can
        only fit as a step whose Hill slope runs off, so the profile jumps
        over the threshold at the 3 µM dose rather than crossing it. GraphPad
        Prism reports that end as undefined; XSTARS does not report 3 µM."""
        wells = {
            "0.03": [98.6, 98.9, 101.7], "0.1": [101.3, 108.4, 102.9],
            "0.3": [94.4, 102.7, 96.8], "1": [100.6, 96.8, 108.1],
            "3": [76.3, 75.5, 81.0], "10": [11.9, 20.2, 4.7],
            "30": [0.8, 1.8, 7.4], "100": [10.9, 7.7, 5.0],
        }
        df = pd.DataFrame({"Control": [99.0, 100.0, 101.0],
                           **{f"{dose} µM": values for dose, values in wells.items()}})
        result, config = self._analyze(df, preset_fit_ic50=True,
                                       preset_fit_method=FitMethod.THREE_PL)
        fit = result.preset.last_result
        assert fit.ic50_95ci[0] is None and fit.midpoint_95ci[0] is None
        assert fit.ic50_95ci[1] == pytest.approx(5.10, rel=1e-3)
        (rows,) = self._fit_rows(result, config)
        assert rows["IC50 95% CI (µM)"] == "not determined – 5.103"

    def test_confidence_interval_is_positive_and_contains_ic50(self):
        preset = CCK8Preset()
        preset.transform(
            self._frame(self._curve(0, 3)),
            CCK8Options(control_group="Control", fit_ic50=True),
        )
        low, high = preset.last_result.ic50_95ci
        assert 0 < low < preset.last_result.ic50 < high
        assert low == pytest.approx(3.0, rel=0.2)

    @pytest.mark.parametrize("method", ["auto", "three_pl", "log_linear"])
    @pytest.mark.parametrize(("curve", "text"), [
        ([99, 98, 97, 95, 92, 88, 85], ">100"),
        ([45, 40, 33, 25, 18, 12, 8], "<0.1"),
    ])
    def test_unreached_ic50_is_a_bound_not_an_extrapolation(self, method, curve, text):
        result, config = self._analyze(
            self._frame(curve), preset_fit_ic50=True,
            preset_fit_method=FitMethod(method),
            preset_dose_figure=DoseFigure.DOSE_RESPONSE,
        )
        assert result.preset.last_result.ic50 is None
        (rows,) = self._fit_rows(result, config)
        assert rows["IC50 (µM)"] == text
        assert "IC50 95% CI (µM)" not in rows
        texts = [_plain(t.get_text()) for t in result.figure.axes[0].texts]
        assert f"IC50 {text[0]} {text[1:]} µM" in texts

    def test_failed_three_pl_fit_is_reported(self):
        with patch("xstars.presets.cck8.curve_fit", side_effect=RuntimeError), \
             pytest.raises(ValueError, match="3PL curve could not be fitted"):
            CCK8Preset().transform(
                self._frame(self._curve(0, 3)),
                CCK8Options(
                    control_group="Control", fit_method="three_pl",
                    figure=DoseFigure.DOSE_RESPONSE,
                ),
            )

    @pytest.mark.parametrize("overrides", [
        {"preset_fit_ic50": True},
        {"preset_dose_figure": DoseFigure.DOSE_RESPONSE},
        {"preset_dose_figure": DoseFigure.BOTH},
    ])
    def test_unreadable_headers_are_an_error_never_another_chart(self, overrides):
        df = self._frame(self._curve(0, 3))
        df.columns = ["Control"] + [f"Dose_{i}" for i in range(1, len(df.columns))]
        with pytest.raises(ValueError, match="'Dose_1' is not a concentration"):
            self._analyze(df, **overrides)

    def test_unparsable_explicit_concentrations_are_an_error(self):
        with pytest.raises(ValueError, match="comma-separated numbers"):
            self._analyze(
                self._frame(self._curve(0, 3)),
                preset_fit_ic50=True, preset_concentrations="1uM,2uM",
            )

    def test_column_order_does_not_change_the_result(self):
        df = self._frame(self._curve(0, 3))
        values = []
        for frame in (df, df[["Control", *df.columns[:0:-1]]]):
            for method in ("three_pl", "log_linear"):
                preset = CCK8Preset()
                preset.transform(frame, CCK8Options(
                    control_group="Control", fit_ic50=True, fit_method=method,
                ))
                values.append(preset.last_result.ic50)
        assert values[0] == pytest.approx(values[2], rel=1e-4)
        assert values[1] == pytest.approx(values[3])

    @pytest.mark.parametrize("curve", [[90, 75, 60, 45, 30, 15, 5],
                                       [99, 98, 97, 95, 92, 88, 85]])
    def test_saved_figures_keep_every_choice(self, curve):
        """Excel artifacts and WPS render payloads both survive JSON."""
        import json

        from xstars import artifacts
        from xstars.application import export

        _, config = self._analyze(
            self._frame(curve), preset_fit_ic50=True,
            preset_readout=ViabilityReadout.INHIBITION,
            preset_dose_figure=DoseFigure.DOSE_RESPONSE,
        )
        config.preset_dose_box = True
        excel = json.loads(json.dumps(artifacts._config_to_dict(config)))
        assert artifacts._config_from_dict(excel) == config
        wps = json.loads(json.dumps(export._config_snapshot(config)))
        assert export._config_from_snapshot(wps) == config
        # Saved before these fields existed.
        for name in ("preset_readout", "preset_dose_figure", "preset_dose_box"):
            del excel[name]
        assert artifacts._config_from_dict(excel).preset_dose_figure is DoseFigure.GROUPS

    def test_figures_saved_before_the_update_still_draw(self):
        from xstars.plot_engine import PlotEngine

        old = CCK8FitInfo(**{
            "concentrations": list(self.CONC),
            "fit_params": {"method": "three_pl", "bottom": 40.0, "top": 100.0,
                           "ic50": 3.0, "hill": 1.0},
            "dose_col_names": [f"{c:g} µM" for c in self.CONC],
        })
        fig = PlotEngine(PrismConfig(ic50_fit_info=old)).plot(
            self._frame(self._curve(40, 3))
        )
        assert "IC50 = 3" in [_plain(t.get_text()) for t in fig.axes[0].texts]


# ── qPCR statistics space ───────────────────────────────────────────────


class TestQPCRStatsSpace:
    def test_stats_input_gate_and_output_labels(self):
        transformed = pd.DataFrame(
            {"Control": [1.0, 2.0, 4.0], "Treatment": [0.5, 1.0, 2.0]},
            index=[3, 4, 5],
        )
        expected = pd.DataFrame(
            np.log2(transformed.to_numpy(dtype=float)),
            index=transformed.index,
            columns=transformed.columns,
        )
        pd.testing.assert_frame_equal(
            stats_input_frame(transformed, QPCRPreset()), expected
        )
        pd.testing.assert_frame_equal(
            stats_input_frame_for_config(
                transformed,
                PrismConfig(experiment_preset=ExperimentPreset.QPCR),
            ),
            expected,
        )

        # Non-qPCR data must pass through unchanged.
        assert stats_input_frame(transformed, WBPreset()) is transformed
        assert stats_input_frame(transformed, None) is transformed
        assert (
            stats_input_frame_for_config(
                transformed,
                PrismConfig(experiment_preset=ExperimentPreset.WB),
            )
            is transformed
        )

        from xstars.stats_engine import StatsEngine

        real = StatsEngine().analyze(expected).to_dataframe()
        original_columns = list(real.columns)
        assert "p-value" in real.columns

        labeled = qpcr_stats_table(real)
        assert PVALUE_LABEL in labeled.columns
        assert "p-value" not in labeled.columns
        assert list(labeled.columns) == [
            "Group A",
            "Group B",
            "Test",
            "Statistic",
            PVALUE_LABEL,
            "Significance",
        ]
        assert list(real.columns) == original_columns

        no_p = pd.DataFrame({"Group A": ["x"], "Significance": ["*"]})
        assert list(qpcr_stats_table(no_p).columns) == list(no_p.columns)
        assert PVALUE_LABEL == "p-value(−ΔΔCt)"
        assert PROCESSED_DATA_SUFFIX == " (2^-ΔΔCt)"

    # The method is pinned so the manual Tukey check stays comparable.
    _TUKEY_ALL_PAIRS = PrismConfig(
        stats_method=StatsMethod.EQUAL_VARIANCE, comparisons=ComparisonMode.ALL_PAIRS
    )

    @staticmethod
    def _assert_tukey_matches_log2(result, transformed):
        from scipy import stats as scipy_stats

        columns = list(transformed.columns)
        log2fc = np.log2(transformed.to_numpy(dtype=float))
        tukey = scipy_stats.tukey_hsd(*[log2fc[:, i] for i in range(len(columns))])
        expected = {
            (columns[i], columns[j]): float(tukey.pvalue[i][j])
            for i in range(len(columns))
            for j in range(i + 1, len(columns))
        }
        actual = {(pair.group_a, pair.group_b): pair.p_value for pair in result.pairs}
        assert actual.keys() == expected.keys()
        for pair, expected_p in expected.items():
            assert actual[pair] == pytest.approx(expected_p, abs=1e-12)

    def test_plain_qpcr_pvalues_match_manual_log2_space(self):
        delta_ct = pd.DataFrame(
            {
                "Control": [0.0, 0.4, -0.2],
                "siRNA": [3.3, 3.1, 3.4],
                "OE": [-2.8, -2.9, -2.7],
            }
        )
        preset = QPCRPreset()
        transformed = preset.transform(delta_ct, QPCROptions(control_group="Control"))
        assert (transformed > 0).all().all()

        from xstars.stats_engine import StatsEngine

        result = StatsEngine(self._TUKEY_ALL_PAIRS).analyze(
            stats_input_frame(transformed, preset)
        )
        assert "ANOVA" in result.decision_path
        self._assert_tukey_matches_log2(result, transformed)

    def test_labeled_qpcr_pvalues_match_manual_log2_space(self):
        labels = pd.Series(["Gene-A", "Gene-A", "Gene-A", "GAPDH", "GAPDH", "GAPDH"])
        ct = pd.DataFrame(
            {
                "Control": [25.0, 25.5, 24.7, 20.0, 20.2, 19.9],
                "Treatment_A": [26.9, 27.5, 27.1, 20.1, 20.0, 20.4],
                "Treatment_B": [24.0, 24.4, 23.7, 20.0, 20.2, 19.9],
            }
        )
        preset = QPCRPreset()
        targets = preset.transform_labeled(
            labels,
            ct,
            QPCROptions(control_group="Control", reference_gene="GAPDH"),
        )
        assert [name for name, _ in targets] == ["Gene-A"]

        from xstars.stats_engine import StatsEngine

        for _name, transformed in targets:
            assert (transformed > 0).all().all()
            result = StatsEngine(self._TUKEY_ALL_PAIRS).analyze(
                stats_input_frame(transformed, preset)
            )
            assert "ANOVA" in result.decision_path
            self._assert_tukey_matches_log2(result, transformed)


# ── Integration: Preset → Stats → Plot ──────────────────────────────────


class TestPresetIntegration:
    """End-to-end: preset transform output feeds into StatsEngine."""

    def test_wb_to_stats(self):
        from xstars.stats_engine import StatsEngine

        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            {
                "Control": rng.uniform(1000, 2000, size=8),
                "Treatment": rng.uniform(2000, 4000, size=8),
            }
        )
        preset = WBPreset()
        opts = WBOptions(control_group="Control")
        transformed = preset.transform(df, opts)

        engine = StatsEngine()
        result = engine.analyze(transformed)
        assert len(result.pairs) >= 1
        assert result.pairs[0].p_value < 1.0

    def test_qpcr_to_stats(self):
        from xstars.stats_engine import StatsEngine

        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            {
                "Control": rng.normal(5.0, 0.3, size=8),
                "KD": rng.normal(8.0, 0.3, size=8),
                "OE": rng.normal(2.0, 0.3, size=8),
            }
        )
        preset = QPCRPreset()
        opts = QPCROptions(control_group="Control")
        transformed = preset.transform(df, opts)
        assert (transformed > 0).all().all()

        engine = StatsEngine()
        result = engine.analyze(stats_input_frame(transformed, preset))
        assert len(result.pairs) >= 1

    def test_wb_to_plot(self):
        import matplotlib

        matplotlib.use("Agg")
        from xstars.plot_engine import PlotEngine
        from xstars.stats_engine import StatsEngine

        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            {
                "Control": rng.uniform(1000, 2000, size=8),
                "Treatment": rng.uniform(2000, 4000, size=8),
            }
        )
        preset = WBPreset()
        opts = WBOptions(control_group="Control")
        transformed = preset.transform(df, opts)

        config = PrismConfig(y_label="Fold Change")
        engine = StatsEngine(config)
        stats = engine.analyze(transformed)

        plotter = PlotEngine(config)
        fig = plotter.plot(transformed, stats)
        assert fig is not None

    def test_cck8_dose_response_chart(self):
        """IC50 fit info triggers dose-response chart with 4PL curve and IC50 markers."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from xstars.plot_engine import PlotEngine

        rng = np.random.default_rng(42)
        concentrations = [0.1, 1.0, 10.0, 100.0]
        df = pd.DataFrame(
            {
                "Control": rng.normal(100, 5, size=6),
                "Dose_1": rng.normal(95, 5, size=6),
                "Dose_2": rng.normal(70, 5, size=6),
                "Dose_3": rng.normal(40, 5, size=6),
                "Dose_4": rng.normal(10, 5, size=6),
            }
        )

        # Run CCK-8 preset to get fit params
        preset = CCK8Preset()
        opts = CCK8Options(
            control_group="Control",
            concentrations=concentrations,
            fit_ic50=True,
        )
        viability = preset.transform(df, opts)
        assert preset.last_result is not None
        assert preset.last_result.fit_params is not None
        assert "method" in preset.last_result.fit_params

        dose_cols = [c for c in viability.columns if c != "Control"]
        fit_info = CCK8FitInfo(
            concentrations=concentrations,
            fit_params=preset.last_result.fit_params,
            dose_col_names=dose_cols,
        )

        config = PrismConfig(y_label="Viability (%)", ic50_fit_info=fit_info)
        plotter = PlotEngine(config)
        fig = plotter.plot(viability)

        assert fig is not None
        ax = fig.axes[0]

        # Should have a log-scale x-axis
        assert ax.get_xscale() == "log"

        # Should have lines (4PL fit curve)
        lines = ax.get_lines()
        assert len(lines) >= 1, "Expected at least one line (4PL fit)"

        # Should have text annotation with IC50
        texts = [_plain(t.get_text()) for t in ax.texts]
        assert any("IC50" in t for t in texts), f"Expected IC50 annotation, got {texts}"

        plt.close(fig)

    def test_cck8_dose_response_linear_scale(self):
        """Narrow concentration range with LINEAR override uses linear x-axis."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from xstars.plot_engine import PlotEngine

        # Narrow range: 1, 2, 5, 8 — ratio = 8, below 10x threshold
        concentrations = [1.0, 2.0, 5.0, 8.0]
        fit_info = CCK8FitInfo(
            concentrations=concentrations,
            fit_params={"bottom": 5, "top": 100, "ic50": 4.0, "hill": 1.5},
            dose_col_names=["D1", "D2", "D3", "D4"],
        )
        df = pd.DataFrame(
            {
                "Control": [100, 98, 102, 99, 101, 97],
                "D1": [92, 95, 90, 93, 91, 94],
                "D2": [70, 72, 68, 71, 69, 73],
                "D3": [35, 38, 32, 36, 34, 37],
                "D4": [12, 15, 10, 13, 11, 14],
            }
        )

        # Force linear
        config = PrismConfig(
            y_label="Viability (%)",
            ic50_fit_info=fit_info,
            preset_dose_axis_scale=DoseAxisScale.LINEAR,
        )
        plotter = PlotEngine(config)
        fig = plotter.plot(df)
        ax = fig.axes[0]
        assert ax.get_xscale() == "linear"
        plt.close(fig)

    def test_cck8_dose_response_auto_selects_linear(self):
        """AUTO mode picks linear when concentration range <= 100x."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from xstars.plot_engine import PlotEngine

        concentrations = [1.0, 2.0, 5.0, 8.0]  # max/min = 8 <= 100
        fit_info = CCK8FitInfo(
            concentrations=concentrations,
            fit_params={"bottom": 5, "top": 100, "ic50": 4.0, "hill": 1.5},
            dose_col_names=["D1", "D2", "D3", "D4"],
        )
        df = pd.DataFrame(
            {
                "Control": [100, 98, 102, 99, 101, 97],
                "D1": [92, 95, 90, 93, 91, 94],
                "D2": [70, 72, 68, 71, 69, 73],
                "D3": [35, 38, 32, 36, 34, 37],
                "D4": [12, 15, 10, 13, 11, 14],
            }
        )

        config = PrismConfig(
            y_label="Viability (%)",
            ic50_fit_info=fit_info,
            preset_dose_axis_scale=DoseAxisScale.AUTO,
        )
        plotter = PlotEngine(config)
        fig = plotter.plot(df)
        ax = fig.axes[0]
        assert ax.get_xscale() == "linear"
        plt.close(fig)

    def test_cck8_dose_response_auto_selects_log(self):
        """AUTO mode picks log when concentration range > 100x."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from xstars.plot_engine import PlotEngine

        concentrations = [0.1, 1.0, 10.0, 100.0]  # max/min = 1000
        fit_info = CCK8FitInfo(
            concentrations=concentrations,
            fit_params={"bottom": 5, "top": 100, "ic50": 5.0, "hill": 1.0},
            dose_col_names=["D1", "D2", "D3", "D4"],
        )
        df = pd.DataFrame(
            {
                "Control": [100, 98, 102, 99, 101, 97],
                "D1": [92, 95, 90, 93, 91, 94],
                "D2": [70, 72, 68, 71, 69, 73],
                "D3": [35, 38, 32, 36, 34, 37],
                "D4": [12, 15, 10, 13, 11, 14],
            }
        )

        config = PrismConfig(
            y_label="Viability (%)",
            ic50_fit_info=fit_info,
            preset_dose_axis_scale=DoseAxisScale.AUTO,
        )
        plotter = PlotEngine(config)
        fig = plotter.plot(df)
        ax = fig.axes[0]
        assert ax.get_xscale() == "log"
        plt.close(fig)

    def test_cck8_fit_info_propagation(self):
        """CCK8FitInfo dataclass stores correct values."""
        fit_info = CCK8FitInfo(
            concentrations=[0.1, 1.0, 10.0],
            fit_params={"bottom": 0, "top": 100, "ic50": 5.0, "hill": 1.0},
            dose_col_names=["D1", "D2", "D3"],
        )
        assert fit_info.concentrations == [0.1, 1.0, 10.0]
        assert fit_info.fit_params["ic50"] == 5.0
        assert len(fit_info.dose_col_names) == 3
