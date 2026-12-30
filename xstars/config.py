"""Default configuration for XSTARS analysis and plotting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

DEFAULT_SETTINGS_PATH = Path.home() / ".xstars" / "settings.json"

# The Default journal palette (D3 category10), the default before 1.6.
DEFAULT_PALETTE: tuple[str, ...] = (
    "#1F77B4", "#D62728", "#2CA02C", "#FF7F0E",
    "#9467BD", "#8C564B", "#E377C2", "#7F7F7F",
    "#BCBD22", "#17BECF",
)
# The XSTARS palette: gray for the control, then muted colors. New settings
# start from it, so the settings window and a program that calls XSTARS draw
# the same colors.
XSTARS_PALETTE: tuple[str, ...] = (
    "#8C9199", "#3A6FB0", "#D65F3C", "#2A9D8F",
    "#B8860B", "#7B5EA7", "#4AA3D8", "#C0588A",
)


class LookVersion(Enum):
    """Drawing rules a figure was made with (see ``xstars.look``).

    Saved with each figure so a redraw keeps its original look.
    """

    V1_5 = "1.5"  # every figure made before XSTARS 1.6
    V1_6 = "1.6"


class BaseTheme(Enum):
    CLASSIC = "classic"  # white bg, no grid, left/bottom spines
    BW = "bw"  # white bg, all spines, light grid
    MINIMAL = "minimal"  # no spines, light grid
    DARK = "dark"  # dark bg, light text, subtle grid


class PalettePreset(Enum):
    DEFAULT = "default"  # original journal colors, no adjustment
    PASTEL = "pastel"  # lighten + desaturate
    DEEP = "deep"  # darken
    VIBRANT = "vibrant"  # boost saturation
    MUTED = "muted"  # desaturate
    COLORBLIND = "colorblind"  # Wong colorblind-safe (overrides base colors)


class FigureStyle(Enum):
    """How groups are filled (from 1.6)."""

    TINT = "tint"  # a light fill of the group color, outlined in the color
    OPEN = "open"  # no fill, outlined in the group color
    SOLID = "solid"  # the group color, outlined in near-black


class FigureSize(Enum):
    """Text, lines, points and the plot area, scaled together (from 1.6)."""

    PAPER = "paper"
    STANDARD = "standard"
    SLIDES = "slides"


FIGURE_SIZE_SCALE: dict[FigureSize, float] = {
    FigureSize.PAPER: 0.7,
    FigureSize.STANDARD: 1.0,
    FigureSize.SLIDES: 1.6,
}


class JournalPalette(Enum):
    DEFAULT = "default"  # D3 category10
    XSTARS = "xstars"  # gray for the control, then muted colors
    COLORBLIND = "colorblind"  # Wong, safe for color vision deficiency
    GRAY = "gray"  # shades of gray, outlined in near-black
    NATURE = "nature"  # Nature Publishing Group
    SCIENCE = "science"  # Science (AAAS)
    CELL = "cell"  # Cell Press
    LANCET = "lancet"  # Lancet
    NEJM = "nejm"  # NEJM
    JAMA = "jama"  # JAMA
    BMJ = "bmj"  # BMJ


class AnnotationFormat(Enum):
    STARS = "stars"  # "***"
    SCIENTIFIC = "scientific"  # "p=1.2e-4"
    LETTERS = "letters"  # a, b, ab over each group (from 1.8), all pairs compared


class StatsMethod(Enum):
    """Which tests to run. Auto does not test assumptions to choose."""

    AUTO = "auto"  # unpaired: equal-variance tests; paired: paired t / repeated measures
    WELCH = "welch"  # parametric, unequal variances
    EQUAL_VARIANCE = "equal_variance"  # parametric, equal variances
    NONPARAMETRIC = "nonparametric"


class DataType(Enum):
    """What the values measure, which decides what Auto runs (from 1.6)."""

    AUTO = "auto"  # ordinal when the values look like scores, else continuous
    CONTINUOUS = "continuous"
    ORDINAL = "ordinal"  # scores and grades: Auto runs the rank tests


DATA_TYPE_LABELS: dict[DataType, str] = {
    DataType.AUTO: "Auto-detect",
    DataType.CONTINUOUS: "Continuous",
    DataType.ORDINAL: "Ordinal (scores)",
}


class PostHoc(Enum):
    """Multiple-comparison test that follows the omnibus test (3+ groups)."""

    AUTO = "auto"  # the recommended test for the method and comparisons
    TUKEY = "tukey"
    DUNNETT = "dunnett"
    GAMES_HOWELL = "games_howell"
    DUNNETT_T3 = "dunnett_t3"
    HOLM_SIDAK = "holm_sidak"
    HOLM = "holm"
    BONFERRONI = "bonferroni"
    DUNN = "dunn"


class GroupedStats(Enum):
    """How a grouped chart (label column + data columns) is analysed (from 1.8)."""

    AUTO = "auto"  # two-way ANOVA; each cluster separately for WB and qPCR targets
    TWO_WAY = "two_way"  # two-way ANOVA with interaction, pooled error
    PER_CLUSTER = "per_cluster"  # the one-way analysis in each cluster


GROUPED_STATS_LABELS: dict[GroupedStats, str] = {
    GroupedStats.AUTO: "Auto",
    GroupedStats.TWO_WAY: "Two-way ANOVA",
    GroupedStats.PER_CLUSTER: "Each cluster separately",
}


class ComparisonMode(Enum):
    """Which pairs of groups are compared."""

    AUTO = "auto"  # each group vs the control when one is recognised
    ALL_PAIRS = "all_pairs"
    VS_CONTROL = "vs_control"  # each group vs ``control_group``


POSTHOC_LABELS: dict[PostHoc, str] = {
    PostHoc.TUKEY: "Tukey",
    PostHoc.DUNNETT: "Dunnett",
    PostHoc.GAMES_HOWELL: "Games-Howell",
    PostHoc.DUNNETT_T3: "Dunnett T3",
    PostHoc.HOLM_SIDAK: "Holm-Šídák",
    PostHoc.HOLM: "Holm",
    PostHoc.BONFERRONI: "Bonferroni",
    PostHoc.DUNN: "Dunn",
}


# The analysis rules a figure was made with. Figures keep their rules when
# they are rebuilt or exported again; new analyses use the current ones.
# 1.8 adds letter marks, the grouped chart, two-way ANOVA and Western blots with
# one experiment per row. Every number a 1.6 analysis gives is unchanged.
ANALYSIS_VERSION = "1.8"
# Figures that do not record a version were made before 1.5.1.
LEGACY_ANALYSIS_VERSION = "1.5.0"
# Rules before 1.6, when Auto ran the same tests on scores as on measurements.
_BEFORE_ORDINAL = frozenset({LEGACY_ANALYSIS_VERSION, "1.5.1"})


def auto_method(version: str = ANALYSIS_VERSION) -> StatsMethod:
    """What Auto runs on unpaired data under the rules of *version*.

    1.5.0 ran Welch tests. From 1.5.1 Auto runs the equal-variance tests, as
    GraphPad Prism does by default: with three values per group Welch tests
    find a real difference far less often.
    """
    return StatsMethod.WELCH if version == LEGACY_ANALYSIS_VERSION else StatsMethod.EQUAL_VARIANCE


def exact_rank_tests(version: str = ANALYSIS_VERSION) -> bool:
    """Whether the rank tests follow the 1.5.1 rules under *version*.

    From 1.5.1 Mann-Whitney, Wilcoxon, Kruskal-Wallis and Friedman give an
    exact P value where GraphPad Prism does, and the normal approximations
    of Mann-Whitney and Wilcoxon have a continuity correction. 1.5.0 used
    SciPy's defaults.
    """
    return version != LEGACY_ANALYSIS_VERSION


def keeps_zero_standards(version: str = ANALYSIS_VERSION) -> bool:
    """Whether ELISA's 4PL and 3PL fits use the 0 standards under *version*.

    1.5.0 left them out; from 1.5.1 they are fitted, as in GraphPad Prism.
    """
    return version != LEGACY_ANALYSIS_VERSION


def detects_ordinal(version: str = ANALYSIS_VERSION) -> bool:
    """Whether Auto-detect may treat the values as scores under *version*.

    From 1.6 Auto runs the rank tests on values that look like scores.
    Figures made earlier keep the tests they were drawn with.
    """
    return version not in _BEFORE_ORDINAL


def posthoc_choices(
    method: StatsMethod, paired: bool, vs_control: bool, ordinal: bool = False
) -> list[PostHoc]:
    """Multiple-comparison tests that fit *method*; the first is recommended.

    For Auto these are the choices of the current Auto method, which runs
    the rank tests when the data are *ordinal*.
    """
    if method is StatsMethod.AUTO:
        method = StatsMethod.NONPARAMETRIC if ordinal else auto_method()
    if method is StatsMethod.NONPARAMETRIC:
        return [PostHoc.DUNN]
    if paired:
        return [PostHoc.HOLM, PostHoc.BONFERRONI]
    if method is StatsMethod.EQUAL_VARIANCE:
        first = PostHoc.DUNNETT if vs_control else PostHoc.TUKEY
        return [first, PostHoc.HOLM_SIDAK, PostHoc.BONFERRONI]
    if vs_control:
        return [PostHoc.DUNNETT_T3]
    return [PostHoc.GAMES_HOWELL, PostHoc.DUNNETT_T3]


class JournalPreset(Enum):
    NONE = "none"
    NATURE = "nature"
    SCIENCE = "science"
    CELL = "cell"
    LANCET = "lancet"
    NEJM = "nejm"
    JAMA = "jama"
    BMJ = "bmj"


class ExperimentPreset(Enum):
    NONE = "none"
    WB = "wb"
    QPCR = "qpcr"
    CCK8 = "cck8"
    ELISA = "elisa"
    # From 1.8: three single-factor presets that are a formula each
    LDH = "ldh"  # cytotoxicity between spontaneous and maximum release
    LUCIFERASE = "luciferase"  # firefly / Renilla, relative to control
    MIGRATION = "migration"  # migration, invasion and colony counts; wound closure
    SUPERPLOT = "superplot"  # IF/IHC nested table: n is biological replicates


class ChartType(Enum):
    BAR_SCATTER = "bar_scatter"
    VIOLIN = "violin"
    BOX = "box"  # from 1.6
    LINE = "line"


class CanvasMode(Enum):
    FIXED = "fixed"  # image size as configured (or journal preset)
    PANEL = "panel"  # fixed height; width grows with the number of groups


class YAxisScale(Enum):
    FIT_BRACKETS = "fit_brackets"  # y-axis extends up through the brackets
    FIT_DATA = "fit_data"  # data fills ~80% of the axis; brackets may sit above it


class BarWidth(Enum):
    """Width per group in Panel mode."""

    NARROW = "narrow"
    MEDIUM = "medium"
    WIDE = "wide"


class ErrorBarType(Enum):
    SEM = "sem"
    SD = "sd"
    CI95 = "ci95"


class QPCRErrorSpace(Enum):
    LOG = "log"  # geometric mean + asymmetric back-transformed error bars
    LINEAR = "linear"  # arithmetic mean + symmetric error bars


class WBNormalize(Enum):
    """What paired WB fold changes are divided by (from 1.8)."""

    EACH_ROW = "each_row"  # each row's own control: control = 1 in every experiment
    CONTROL_MEAN = "control_mean"  # the mean of the control column: control gets error bars


class DoseAxisScale(Enum):
    AUTO = "auto"  # log if range > 100×, linear otherwise
    LOG = "log"
    LINEAR = "linear"


class ViabilityReadout(Enum):
    VIABILITY = "viability"
    INHIBITION = "inhibition"  # 100 % minus viability


class CountReadout(Enum):
    """What the migration / invasion / colony preset reports (from 1.8)."""

    COUNT = "count"  # the values as entered (cells per field, colonies per well)
    RELATIVE = "relative"  # percent of the control's mean
    CLOSURE = "closure"  # wound closure: 0 h area rows on top, later rows below


class TechAggregate(Enum):
    """How technical measurements become one value per biological replicate."""

    MEAN = "mean"
    MEDIAN = "median"


class SuperplotTest(Enum):
    """Which test SuperPlot runs. Nested is never chosen automatically."""

    MEANS = "means"  # average technical replicates, then the existing tests
    NESTED = "nested"  # nested t-test or nested ANOVA


# Quartiles of fewer wells say nothing about the spread.
MIN_BOX_WELLS = 5


class DoseFigure(Enum):
    """What the viability / inhibition preset draws."""

    GROUPS = "groups"  # compare groups with the usual chart types
    DOSE_RESPONSE = "dose_response"  # curve over the header concentrations
    BOTH = "both"  # one image of each

    @classmethod
    def from_choices(cls, groups: bool, curve: bool) -> DoseFigure:
        if groups and curve:
            return cls.BOTH
        return cls.DOSE_RESPONSE if curve else cls.GROUPS

    @property
    def shows_groups(self) -> bool:
        return self is not DoseFigure.DOSE_RESPONSE

    @property
    def shows_curve(self) -> bool:
        return self is not DoseFigure.GROUPS


class FitMethod(Enum):
    AUTO = "auto"  # try 3PL first, fallback to log-linear
    THREE_PL = "three_pl"  # 3-parameter logistic (top fixed at 100)
    LOG_LINEAR = "log_linear"  # log-linear interpolation


@dataclass
class PrismConfig:
    """All user-configurable settings for a single analysis run."""

    # Chart
    chart_type: ChartType = ChartType.BAR_SCATTER
    error_bar: ErrorBarType = ErrorBarType.SEM
    show_points: bool = True
    point_size: float = 5.0
    point_alpha: float = 0.7

    # Statistics. The test choice and Paired describe one data set, so they
    # are not saved as defaults for the next analysis.
    paired: bool = False
    stats_method: StatsMethod = StatsMethod.AUTO
    data_type: DataType = DataType.AUTO
    posthoc: PostHoc = PostHoc.AUTO
    comparisons: ComparisonMode = ComparisonMode.AUTO
    alpha: float = 0.05
    annotation_format: AnnotationFormat = AnnotationFormat.STARS
    # The control for VS_CONTROL. With AUTO, a name here (or the preset's
    # control) is used when it is one of the groups.
    control_group: str | None = None
    # Comparisons whose brackets are not drawn, as [group_a, group_b] pairs.
    # Display only: statistics and the stats table keep every comparison.
    hidden_comparisons: list[list[str]] = field(default_factory=list)
    # From 1.8, a table with a label column drawn as one grouped chart: each
    # label is a cluster, each data column a series. Describes one data set,
    # so it is not saved as a default for the next analysis.
    grouped_chart: bool = False
    grouped_stats: GroupedStats = GroupedStats.AUTO
    swap_factors: bool = False  # clusters from the data columns instead
    # Uppercase letters over each cluster, comparing the clusters (two-way
    # ANOVA, estimated marginal means). Display only.
    cluster_letters: bool = False
    # Rules the analysis follows (see ANALYSIS_VERSION). Not a setting: a
    # figure restored without it was made by 1.5.0 or earlier.
    analysis_version: str = ANALYSIS_VERSION

    # Labels
    y_label: str = "Value"
    x_label: str = ""
    title: str = ""

    # Theme
    journal_preset: JournalPreset = JournalPreset.NONE
    base_theme: BaseTheme = BaseTheme.CLASSIC
    palette_preset: PalettePreset = PalettePreset.DEFAULT
    journal_palette: JournalPalette = JournalPalette.XSTARS
    # From 1.6 these three replace the base theme, journal typography and
    # color style, which only figures made before 1.6 still use.
    figure_style: FigureStyle = FigureStyle.TINT
    frame: bool = False  # a box around the plot instead of two axes
    figure_size: FigureSize = FigureSize.STANDARD

    # Figure
    canvas_mode: CanvasMode = CanvasMode.FIXED
    bar_width: BarWidth = BarWidth.MEDIUM
    y_axis_scale: YAxisScale = YAxisScale.FIT_BRACKETS
    fig_width: float = 4.0
    fig_height: float = 3.5
    dpi: int = 300

    # Colors
    palette: list[str] = field(default_factory=lambda: list(XSTARS_PALETTE))

    # Drawing rules. New figures use the current ones; not a saved setting.
    look_version: LookVersion = LookVersion.V1_6

    # Significance display
    show_ns: bool = True  # show "ns" for non-significant pairs
    bracket_feet: bool = False  # short ends on significance brackets (from 1.6)

    # Output options
    output_stats: bool = True  # write stats table to Excel
    output_data: bool = True  # write processed data table to Excel

    # Export
    export_path: str = ""  # empty = no file export; set to path to save chart
    # Fingerprint of the analyzed table (xstars.fingerprint), written into
    # saved figure files. Belongs to one data set: never saved as a default.
    data_sha256: str = ""
    # Where that table was selected: workbook file name (never a path), sheet
    # and A1 range. Written into saved figures with the fingerprint so a
    # figure says where to look; "" when unknown. Never saved as a default.
    source_workbook: str = ""
    source_sheet: str = ""
    source_range: str = ""
    export_format: str = "png"  # png, tiff, jpg, svg, pdf
    export_dpi: int = 300  # 150, 300, 600, 1200

    # Experiment preset
    experiment_preset: ExperimentPreset = ExperimentPreset.NONE
    preset_control_group: str = ""
    preset_has_reference: bool = False  # WB: labeled reference protein mode
    preset_reference_protein: str = ""  # WB: which protein is the reference
    preset_input_format: str = "delta_ct"  # qPCR: "delta_ct" or "raw_ct"
    preset_reference_gene: str = ""  # qPCR: which gene is the reference
    preset_qpcr_error_space: QPCRErrorSpace = QPCRErrorSpace.LOG  # qPCR: err space
    # WB, from 1.8: each row is one independent experiment (a membrane, or one
    # pass of the lanes on it) instead of independent samples. The ratios are
    # tested on the log scale, matched by row (see matched_wb_rows). This is not
    # ``paired``, which means the same as for any other data.
    preset_wb_matched: bool = False
    # Then divide each row by its own control, or by the mean of the controls.
    # The tests are the same either way.
    preset_wb_normalize: WBNormalize = WBNormalize.EACH_ROW
    preset_blank_group: str = ""  # CCK-8: blank column name
    preset_readout: ViabilityReadout = ViabilityReadout.VIABILITY
    preset_dose_figure: DoseFigure = DoseFigure.GROUPS
    preset_fit_ic50: bool = False  # CCK-8: report IC50 (either figure)
    # CCK-8: comma-separated doses that override the column headers. Not in the
    # dialog; kept for callers and for settings saved with older figures.
    preset_concentrations: str = ""
    preset_dose_axis_scale: DoseAxisScale = DoseAxisScale.AUTO  # CCK-8: x-axis scale
    preset_fit_method: FitMethod = FitMethod.AUTO  # CCK-8: IC50 fitting method
    preset_dose_box: bool = False  # CCK-8: box plot at each dose of the curve
    preset_max_group: str = ""  # LDH: the maximum release column (1.8)
    preset_count_readout: CountReadout = CountReadout.COUNT  # migration (1.8)
    # Migration: keep one n per row unless the table has sample IDs and this is on.
    preset_aggregate_by_sample: bool = False
    # SuperPlot (IF/IHC nested tables)
    preset_tech_aggregate: TechAggregate = TechAggregate.MEAN
    preset_superplot_test: SuperplotTest = SuperplotTest.MEANS
    preset_superplot_bars: bool = True  # group mean bars behind the SuperPlot points
    preset_group_column: str = ""
    preset_bio_column: str = ""
    preset_tech_column: str = ""
    preset_value_column: str = ""
    # Nested table kept for the figure; not a saved setting.
    superplot_data: object | None = None

    # Survival analysis (Kaplan–Meier). Not an ExperimentPreset: the Excel /
    # WPS ribbon and MCP list_presets stay for a follow-up. Defaults match
    # the locked v1.9.0 survival design.
    survival_test: str = "logrank"  # or "gehan_breslow_wilcoxon" when chosen
    survival_event_code: int = 1
    survival_censor_code: int = 0
    survival_time_unit: str = ""
    survival_pairwise: str = "holm"  # or "bonferroni"
    survival_ci_band: bool = False
    survival_median_line: bool = False
    survival_cox: bool = False  # refused: multivariable Cox stays unsupported

    # ELISA
    preset_elisa_fit_method: str = "auto"  # standard_curve fit method
    preset_elisa_use_existing_params: bool = False  # skip std curve, use user params
    preset_elisa_existing_params: str = ""  # JSON string of param dict

    # CCK-8 IC50 dose-response (transient, not persisted)
    ic50_fit_info: object | None = None

    # ELISA fit result (transient, not persisted)
    elisa_fit_result: object | None = None

    # xlwings insertion
    insert_offset_cols: int = 2  # columns to the right of selection

    # Show a line in the settings window when a newer release is out (1.7)
    check_updates: bool = True

    # ---- persistence ----

    def to_dict(self) -> dict:
        """Serialize to a JSON-friendly dict."""
        d = asdict(self)
        # Convert enums to their string values
        d["canvas_mode"] = self.canvas_mode.value
        d["bar_width"] = self.bar_width.value
        d["y_axis_scale"] = self.y_axis_scale.value
        d["chart_type"] = self.chart_type.value
        d["error_bar"] = self.error_bar.value
        d["annotation_format"] = self.annotation_format.value
        d["journal_preset"] = self.journal_preset.value
        d["base_theme"] = self.base_theme.value
        d["palette_preset"] = self.palette_preset.value
        d["journal_palette"] = self.journal_palette.value
        d["figure_style"] = self.figure_style.value
        d["figure_size"] = self.figure_size.value
        d["experiment_preset"] = self.experiment_preset.value
        # Drop transient fields that shouldn't persist
        for key in (
            "export_path",
            "data_sha256",
            "source_workbook",
            "source_sheet",
            "source_range",
            "look_version",
            "paired",
            "stats_method",
            "data_type",
            "posthoc",
            "comparisons",
            "control_group",
            "hidden_comparisons",
            "grouped_chart",
            "grouped_stats",
            "swap_factors",
            "cluster_letters",
            "analysis_version",
            "preset_control_group",
            "preset_has_reference",
            "preset_reference_protein",
            "preset_reference_gene",
            "preset_qpcr_error_space",
            "preset_wb_matched",
            "preset_wb_normalize",
            "preset_input_format",
            "preset_blank_group",
            "preset_readout",
            "preset_dose_figure",
            "preset_fit_ic50",
            "preset_concentrations",
            "preset_dose_axis_scale",
            "preset_fit_method",
            "preset_dose_box",
            "preset_max_group",
            "preset_count_readout",
            "preset_aggregate_by_sample",
            "preset_tech_aggregate",
            "preset_superplot_test",
            "preset_superplot_bars",
            "preset_group_column",
            "preset_bio_column",
            "preset_tech_column",
            "preset_value_column",
            "superplot_data",
            "ic50_fit_info",
            "preset_elisa_fit_method",
            "preset_elisa_use_existing_params",
            "preset_elisa_existing_params",
            "elisa_fit_result",
        ):
            d.pop(key, None)
        return d

    def save(self, path: Path | None = None) -> None:
        """Save current settings to a JSON file."""
        path = path or DEFAULT_SETTINGS_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> PrismConfig:
        """Load settings from JSON, falling back to defaults for missing keys."""
        path = path or DEFAULT_SETTINGS_PATH
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return cls()
        # Map enum strings back
        enum_map = {
            "canvas_mode": CanvasMode,
            "bar_width": BarWidth,
            "y_axis_scale": YAxisScale,
            "chart_type": ChartType,
            "error_bar": ErrorBarType,
            "annotation_format": AnnotationFormat,
            "journal_preset": JournalPreset,
            "base_theme": BaseTheme,
            "palette_preset": PalettePreset,
            "journal_palette": JournalPalette,
            "figure_style": FigureStyle,
            "figure_size": FigureSize,
            "experiment_preset": ExperimentPreset,
        }
        kwargs: dict = {}
        defaults = cls()
        for f in cls.__dataclass_fields__:
            if f in (
                "export_path",
                "data_sha256",
            "source_workbook",
            "source_sheet",
            "source_range",
                "look_version",
                "paired",
                "stats_method",
                "data_type",
                "posthoc",
                "comparisons",
                "control_group",
                "hidden_comparisons",
                "grouped_chart",
                "grouped_stats",
                "swap_factors",
                "cluster_letters",
                "analysis_version",
                "preset_control_group",
                "preset_has_reference",
                "preset_reference_protein",
                "preset_reference_gene",
                "preset_wb_matched",
                "preset_wb_normalize",
                "preset_input_format",
                "preset_blank_group",
                "preset_readout",
                "preset_dose_figure",
                "preset_dose_box",
                "preset_fit_ic50",
                "preset_max_group",
                "preset_count_readout",
                "preset_aggregate_by_sample",
                "preset_tech_aggregate",
                "preset_superplot_test",
                "preset_superplot_bars",
                "preset_group_column",
                "preset_bio_column",
                "preset_tech_column",
                "preset_value_column",
                "superplot_data",
                "ic50_fit_info",
                "preset_elisa_fit_method",
                "preset_elisa_use_existing_params",
                "preset_elisa_existing_params",
                "elisa_fit_result",
            ):
                continue
            if f in raw:
                val = raw[f]
                if f in enum_map:
                    try:
                        val = enum_map[f](val)
                    except ValueError:
                        val = getattr(defaults, f)
                kwargs[f] = val
        if "figure_style" not in raw:
            _theme_from_before_1_6(kwargs)
        return cls(**kwargs)


def matched_wb_rows(config: PrismConfig) -> bool:
    """Whether this is a Western blot with one experiment per row.

    Its ratios are tested on the log scale, matched by row: the ratio paired
    t-test, or repeated-measures ANOVA on the logs.
    """
    return config.experiment_preset is ExperimentPreset.WB and config.preset_wb_matched


# Palettes the settings window offers from 1.6.
FIGURE_PALETTES: tuple[JournalPalette, ...] = (
    JournalPalette.XSTARS,
    JournalPalette.COLORBLIND,
    JournalPalette.GRAY,
    JournalPalette.NATURE,
    JournalPalette.LANCET,
    JournalPalette.NEJM,
)

PALETTE_LABELS: dict[JournalPalette, str] = {
    JournalPalette.XSTARS: "XSTARS",
    JournalPalette.COLORBLIND: "Colorblind",
    JournalPalette.GRAY: "Gray",
    JournalPalette.NATURE: "NPG",
    JournalPalette.LANCET: "Lancet",
    JournalPalette.NEJM: "NEJM",
}


def _theme_from_before_1_6(kwargs: dict) -> None:
    """Carry a settings file written before 1.6 over to the three settings.

    A palette 1.6 still offers is kept; the color-blind style becomes the
    color-blind palette; anything else starts from the XSTARS palette. The
    old base theme, journal typography and color style stay in the file but
    new figures do not use them.
    """
    from .styles import get_palette

    journal = kwargs.get("journal_palette", JournalPalette.DEFAULT)
    preset = kwargs.get("palette_preset", PalettePreset.DEFAULT)
    if preset is PalettePreset.COLORBLIND:
        journal = JournalPalette.COLORBLIND
    elif preset is not PalettePreset.DEFAULT or journal not in FIGURE_PALETTES:
        journal = JournalPalette.XSTARS
    kwargs["journal_palette"] = journal
    kwargs["palette_preset"] = PalettePreset.DEFAULT
    kwargs["palette"] = get_palette(PalettePreset.DEFAULT, journal)
    kwargs["frame"] = kwargs.get("base_theme") is BaseTheme.BW
