"""Group comparisons: choose the tests, run them, and record what ran.

Auto does not test assumptions to choose a method: on a few values a
normality or variance pre-test mostly adds error. Unpaired data get the
equal-variance tests, as in GraphPad Prism (the unpaired t-test; one-way
ANOVA followed by Tukey, or Dunnett against a control). Figures made by
1.5.0, whose Auto ran Welch tests, keep them (config.auto_method). Paired
data get the paired t-test, or repeated-measures ANOVA with the
Geisser-Greenhouse correction followed by paired t-tests with Holm's
correction. Shapiro-Wilk and Brown-Forsythe still run and are
reported. The method and the multiple-comparison test can also be chosen.

From 1.6 Auto runs the rank tests on scores (ordinal data): values the
user marks as Ordinal, or that look like scores under Auto-detect (see
data_type.py). Figures made earlier keep their tests.

Comparisons against a control are corrected for the k - 1 comparisons made,
not for every pair.

The rank tests (Mann-Whitney, Wilcoxon, Kruskal-Wallis, Friedman) give an
exact P value where GraphPad Prism does, ties included (see exact.py), and
the summary says whether the P value is exact.

From 1.8 a Western blot with one experiment per row is tested as
log ratios, matched by row: GraphPad Prism's ratio paired t-test for two
groups, repeated-measures ANOVA on the logs for more. Dividing a row by its
own control, or every row by the mean of the controls, then gives the same
P values (see config.matched_wb_rows).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import integrate, stats

from .config import (
    AnnotationFormat,
    POSTHOC_LABELS,
    ComparisonMode,
    DataType,
    PostHoc,
    PrismConfig,
    StatsMethod,
    auto_method,
    detects_ordinal,
    exact_rank_tests,
    matched_wb_rows,
    posthoc_choices,
)
from .control import find_control_group
from .letters import compact_letters, means_order
from .data_type import Levels, ordinal_levels
from .exact import (
    friedman_exact_p,
    kruskal_exact_p,
    mann_whitney_exact_p,
    wilcoxon_exact_p,
)

__all__ = [
    "POSTHOC_LABELS",
    "PairResult",
    "StatsEngine",
    "StatsResult",
    "posthoc_choices",
    "resolve_control",
]


# ------------------------------------------------------------------
# Result container
# ------------------------------------------------------------------

@dataclass
class PairResult:
    """Result for one pairwise comparison."""
    group_a: str
    group_b: str
    test_name: str
    statistic: float
    p_value: float
    stars: str


@dataclass
class StatsResult:
    """Container for all statistical results of one analysis."""

    # One-line description, e.g. "Auto: 4 groups → Welch's ANOVA → Dunnett T3"
    decision_path: str

    # Normality, per group; NaN where it could not be tested
    normality_test: str  # "Shapiro-Wilk"
    normality_pvalues: dict[str, float] = field(default_factory=dict)
    all_normal: bool = False

    # Variance homogeneity (unpaired data only)
    variance_test: str | None = None
    variance_p: float | None = None
    equal_variance: bool | None = None

    # Omnibus test — None for 2 groups
    omnibus_test: str | None = None
    omnibus_statistic: float | None = None
    omnibus_p: float | None = None

    # Pairwise results
    pairs: list[PairResult] = field(default_factory=list)

    # Added in 1.5. Figures saved by older versions restore with the defaults.
    selection: str = ""  # "Auto" or "User"
    method: str = ""  # what ran, e.g. "Welch's ANOVA + Games-Howell"
    auto_method: str = ""  # what Auto runs on the same data and comparisons
    control_group: str | None = None  # None: all pairwise
    omnibus_df: tuple[float, float] | None = None
    sphericity_epsilon: float | None = None  # Geisser-Greenhouse
    paired_rows: int | None = None  # complete rows a paired analysis used
    excluded_rows: int = 0  # paired rows left out for a missing value
    summary: list[list[str]] = field(default_factory=list)  # label, value rows
    # Added in 1.5.1: whether a rank test's P value is exact (None: no rank test)
    p_exact: bool | None = None
    # Added in 1.6: whether the data were analysed as ordinal (scores), and
    # the Data type row of the summary ("" for figures made earlier)
    ordinal: bool = False
    data_type: str = ""
    auto_reason: str = ""  # why Auto ran what it ran, e.g. "ordinal data detected"
    # Added in 1.8: compact letter display, group -> letters ({} when off)
    letters: dict[str, str] = field(default_factory=dict)
    # Added in 1.8: a grouped chart's statistics (xstars.two_way.GroupedResult).
    # Its comparisons belong to clusters, so ``pairs`` is empty then.
    grouped: Any = None
    # Added in 1.8: WB with one experiment per row, tested as log ratios
    log_ratios: bool = False
    # Added in 1.8.1: reasons to look at the design or the test again. They are
    # also Note rows of the summary, and never change a test or a P value.
    cautions: list[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a summary DataFrame of pairwise results.

        For a grouped chart: the comparisons within each cluster, with the
        cluster in the first column.
        """
        if self.grouped is not None:
            return self.grouped.within_table()
        rows = []
        for p in self.pairs:
            rows.append({
                "Group A": p.group_a,
                "Group B": p.group_b,
                "Test": p.test_name,
                "Statistic": p.statistic,
                "p-value": p.p_value,
                "Significance": p.stars,
            })
        columns = ["Group A", "Group B", "Test", "Statistic", "p-value", "Significance"]
        return pd.DataFrame(rows, columns=columns)

    @property
    def pair_tuples(self) -> list[tuple[str, str]]:
        """Return list of (group_a, group_b) for annotation."""
        return [(p.group_a, p.group_b) for p in self.pairs]

    @property
    def p_values(self) -> list[float]:
        return [p.p_value for p in self.pairs]


# ------------------------------------------------------------------
# Choices
# ------------------------------------------------------------------

def resolve_control(config: PrismConfig, groups: Sequence[str]) -> str | None:
    """The group every other group is compared with, or None for all pairs."""
    mode = config.comparisons
    if config.annotation_format is AnnotationFormat.LETTERS:
        # Letters summarise every pair; a control-only set has too few.
        if mode is ComparisonMode.VS_CONTROL:
            raise ValueError(
                "Letters need every pair compared; choose All pairs (or Auto) "
                "under Comparisons, or stars instead of letters."
            )
        return None
    if mode is ComparisonMode.ALL_PAIRS:
        return None
    if mode is ComparisonMode.VS_CONTROL:
        if config.control_group not in groups:
            raise ValueError(
                f"Control group '{config.control_group}' is not one of the groups."
            )
        return config.control_group
    for name in (config.control_group, config.preset_control_group):
        if name and name in groups:
            return name
    return find_control_group(groups)


# ------------------------------------------------------------------
# Formatting
# ------------------------------------------------------------------

def _stars(p: float, alpha: float = 0.05) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p <= 0.0001:
        return "****"
    if p <= 0.001:
        return "***"
    if p <= 0.01:
        return "**"
    if p <= alpha:
        return "*"
    return "ns"


def _fmt_p(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"


def _fmt_df(df: float) -> str:
    return f"{df:.0f}" if abs(df - round(df)) < 1e-9 else f"{df:.2f}"


# ------------------------------------------------------------------
# Distributions
# ------------------------------------------------------------------

# Gauss-Hermite nodes for E[g(Z)], Z standard normal.
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(64)
_GH_Z = np.sqrt(2.0) * _GH_X
_GH_WZ = _GH_W / np.sqrt(np.pi)


def _mean_over_scale(func: Callable[[float], float], df: float, c: float) -> float:
    """E[func(S)] for S = sqrt(chi2(df) / df), a t statistic's denominator.

    *c* is the critical value; the integrand changes fastest near s = 1/c.
    """
    if not np.isfinite(df) or df > 1e6:
        return float(func(1.0))
    dist = stats.chi(df, scale=1.0 / np.sqrt(df))
    upper = float(dist.isf(1e-17))
    marks = (1.0, 1.0 / c, 3.0 / c, 6.0 / c) if c > 0 else (1.0,)
    points = sorted({x for x in marks if 0.0 < x < upper})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        value, _ = integrate.quad(
            lambda s: func(s) * dist.pdf(s), 0.0, upper,
            points=points, limit=400, epsabs=0.0, epsrel=1e-10,
        )
    return float(min(max(value, 0.0), 1.0))


def _max_modulus_p(t: float, comparisons: int, df: float) -> float:
    """P(max |T_j| >= |t|) for independent t statistics (Dunnett T3)."""
    c = abs(t)

    def outside(s: float) -> float:
        tail = 2.0 * stats.norm.sf(c * s)
        return 1.0 if tail >= 1.0 else float(-np.expm1(comparisons * np.log1p(-tail)))

    return _mean_over_scale(outside, df, c)


def _dunnett_p(t: float, weights: Sequence[float], df: float) -> float:
    """P(max |T_j| >= |t|) for Dunnett's many-to-one t statistics.

    T_j compares group j with the control; corr(T_i, T_j) = w_i w_j with
    w_j = sqrt(n_j / (n_j + n_control)). Exact (Dunnett 1955), no sampling.
    """
    c = abs(t)
    w = np.asarray(weights, dtype=float)[:, None]
    root = np.sqrt(1.0 - w**2)

    def outside(s: float) -> float:
        upper = stats.norm.cdf((c * s - w * _GH_Z) / root)
        lower = stats.norm.cdf((-c * s - w * _GH_Z) / root)
        return 1.0 - float(np.sum(_GH_WZ * np.prod(upper - lower, axis=0)))

    return _mean_over_scale(outside, df, c)


def _adjust(raw: Sequence[float], how: PostHoc) -> list[float]:
    """Correct raw p-values for the family of comparisons they belong to."""
    p = np.asarray(raw, dtype=float)
    m = len(p)
    if how is PostHoc.BONFERRONI:
        return np.minimum(p * m, 1.0).tolist()
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):  # NaN sorts last
        left = m - rank
        if not np.isfinite(p[index]):
            adjusted[index] = np.nan
            continue
        if how is PostHoc.HOLM_SIDAK:
            value = -np.expm1(left * np.log1p(-p[index])) if p[index] < 1 else 1.0
        else:  # Holm
            value = min(1.0, left * p[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


# ------------------------------------------------------------------
# Cautions: the test runs as chosen, with a note that it may not fit
# ------------------------------------------------------------------

# How many times larger the squared standard error of a comparison is than
# the equal-SD test takes it to be, before XSTARS says so. With equal SDs
# this is reached by chance in 0 to 9 % of tables (validation/simulations).
SPREAD_RATIO = 2.0


PAIRED_ADVICE = "choose Paired, or One experiment per row for a Western blot"


def own_control_caution(
    names: Sequence[str], arrays: Sequence[np.ndarray], advice: str = PAIRED_ADVICE
) -> list[str]:
    """Each row divided by its own control: one group is 1 (or 100) throughout.

    That group then has no spread, and an unpaired t-test of three experiments
    finds a difference where there is none about twice as often as it should.
    Whole numbers are left alone when the constant is 1, as counts and scores
    can be 1 throughout.
    """
    for name, values in zip(names, arrays, strict=True):
        if len(values) < 2 or np.ptp(values) != 0 or values[0] not in (1.0, 100.0):
            continue
        others = np.concatenate([a for n, a in zip(names, arrays, strict=True) if n != name])
        if np.ptp(others) == 0 or (values[0] == 1.0 and np.all(others == np.round(others))):
            continue
        return [
            f"Every value of {name} is {values[0]:g}. If each row was divided by its own "
            f"control, an unpaired test can find too many false differences: {advice}."
        ]
    return []


def unequal_spread_caution(
    names: list[str], arrays: Sequence[np.ndarray], control: str | None
) -> list[str]:
    """A small group that varies much more than the others, under an equal-SD test.

    The test then uses too small an error for that group's comparisons. Groups
    of equal size are left alone: there Welch's test gains little.
    """
    sizes = np.array([len(a) for a in arrays], dtype=float)
    if sizes.min() < 2 or sizes.min() == sizes.max():
        return []
    variances = np.array([np.var(a, ddof=1) for a in arrays])
    pooled = float(((sizes - 1) * variances).sum() / (sizes - 1).sum())
    if not pooled > 0:
        return []
    errors = variances / sizes
    worst, widest = 0.0, names[0]
    for a, b in _comparison_set(names, control):
        i, j = names.index(a), names.index(b)
        ratio = (errors[i] + errors[j]) / (pooled * (1 / sizes[i] + 1 / sizes[j]))
        if ratio > worst:
            worst, widest = float(ratio), names[i if errors[i] > errors[j] else j]
    if worst < SPREAD_RATIO or sizes[names.index(widest)] == sizes.max():
        return []
    welch = "Welch's t-test" if len(names) == 2 else "Welch's ANOVA"
    return [
        f"{widest} varies much more than the other groups and has fewer values, so "
        f"the equal-SD test can find too many false differences. {welch} does not assume "
        "equal SDs."
    ]


# ------------------------------------------------------------------
# Engine
# ------------------------------------------------------------------

@dataclass
class _Groups:
    names: list[str]
    arrays: list[np.ndarray]

    def index(self, name: str) -> int:
        return self.names.index(name)


class StatsEngine:
    """Compare the groups (columns) of wide-format data."""

    def __init__(self, config: PrismConfig | None = None) -> None:
        self.config = config or PrismConfig()

    def analyze(self, df_wide: pd.DataFrame) -> StatsResult:
        """Main entry point. *df_wide* has columns = groups, rows = replicates."""
        cfg = self.config
        names = list(df_wide.columns)
        k = len(names)
        if k < 2:
            raise ValueError("Need at least 2 groups for comparison.")

        control = resolve_control(cfg, names)
        experiments = matched_wb_rows(cfg)  # one experiment per row: matched by row
        paired = cfg.paired or experiments

        excluded = 0
        if paired:
            values = df_wide.to_numpy(dtype=float)
            complete = ~np.isnan(values).any(axis=1)
            excluded = int((~complete).sum())
            values = values[complete]
            if len(values) < 2:
                raise ValueError(
                    "One experiment per row needs at least 2 rows with a value in every group."
                    if experiments else
                    "Paired analysis needs at least 2 rows with a value in every group."
                )
            arrays = [values[:, j] for j in range(k)]
        else:
            arrays = [df_wide[g].dropna().to_numpy(dtype=float) for g in names]

        # Scores (ordinal data) get the rank tests under Auto from 1.6.
        detect = detects_ordinal(cfg.analysis_version)
        levels = ordinal_levels(arrays) if detect else None
        ordinal = cfg.data_type is DataType.ORDINAL or (
            cfg.data_type is DataType.AUTO and levels is not None
        )
        auto = StatsMethod.NONPARAMETRIC if ordinal else auto_method(cfg.analysis_version)
        log_ratios = self._log_ratios(paired)
        if log_ratios:
            arrays = _logs(names, arrays)
        # What runs: Auto stands for the method of the figure's rules
        method = auto if cfg.stats_method is StatsMethod.AUTO else cfg.stats_method
        parametric = method is not StatsMethod.NONPARAMETRIC
        posthoc = self._posthoc(method, paired, control is not None) if k > 2 else None

        if not paired and parametric:
            small = [str(g) for g, a in zip(names, arrays) if len(a) < 2]
            if small:
                raise ValueError(
                    "Each group needs at least 2 values for a t-test or ANOVA: "
                    + ", ".join(small) + "."
                )
        data = _Groups(names, arrays)

        result = StatsResult(
            decision_path="",
            normality_test="Shapiro-Wilk",
            control_group=control if k > 2 else None,
            paired_rows=len(arrays[0]) if paired else None,
            excluded_rows=excluded,
            ordinal=ordinal and not parametric,
            log_ratios=log_ratios,
        )
        notes: list[str] = []
        if detect or cfg.data_type is not DataType.AUTO:
            result.data_type = _data_type_text(cfg.data_type, levels)
        if ordinal and parametric:
            rank = (
                _two_group_name(paired, StatsMethod.NONPARAMETRIC) if k == 2
                else f"{_omnibus_name(paired, StatsMethod.NONPARAMETRIC)} + Dunn"
            )
            notes.append(f"These values look like scores; {rank} usually fits them better.")
        if not paired and method is not StatsMethod.WELCH and levels is None:
            result.cautions += own_control_caution(names, arrays)
        if not paired and method is StatsMethod.EQUAL_VARIANCE:
            result.cautions += unequal_spread_caution(names, arrays, control)
        notes += result.cautions
        self._assumptions(data, paired, result)

        if k == 2:
            test_name = self._two_groups(data, paired, method, control, result, notes)
            result.method = test_name
            result.auto_method = _two_group_name(paired, auto, log_ratios)
            path = (
                f"2 groups{_design_tag(paired, experiments)}{_ordinal_tag(ordinal)}"
                f"{_log_tag(log_ratios)} → {test_name}"
            )
        else:
            assert posthoc is not None
            comparisons = _comparison_set(names, control)
            omnibus = self._omnibus(data, paired, method, result, notes)
            self._posthocs(data, paired, method, posthoc, comparisons, result)
            label = POSTHOC_LABELS[posthoc]
            result.method = f"{omnibus} + {label}"
            auto_posthoc = posthoc_choices(auto, paired, control is not None)[0]
            result.auto_method = (
                f"{_omnibus_name(paired, auto)} + "
                f"{POSTHOC_LABELS[auto_posthoc]}"
            )
            target = f" vs {control}" if control is not None else ""
            path = (
                f"{k} groups{_design_tag(paired, experiments)}{_ordinal_tag(ordinal)}"
                f"{_log_tag(log_ratios)} → {omnibus} → {label}{target}"
            )

        user = cfg.stats_method is not StatsMethod.AUTO or cfg.posthoc is not PostHoc.AUTO
        result.selection = "User" if user else "Auto"
        result.auto_reason = (
            "" if not ordinal
            else "Data type set to Ordinal" if cfg.data_type is DataType.ORDINAL
            else "ordinal data detected"
        )
        result.decision_path = f"{result.selection}: {path}"
        if cfg.annotation_format is AnnotationFormat.LETTERS:
            means = dict(zip(names, _letter_ranking(arrays, paired, parametric), strict=True))
            letters = compact_letters(means_order(means), (
                (pair.group_a, pair.group_b) for pair in result.pairs
                if np.isfinite(pair.p_value) and pair.p_value < cfg.alpha
            ))
            result.letters = {name: letters[name] for name in names}
        result.summary = self._summary(result, k, notes)
        return result

    def _log_ratios(self, paired: bool) -> bool:
        return paired and matched_wb_rows(self.config)

    # ------------------------------------------------------------------
    # Choices
    # ------------------------------------------------------------------

    def _posthoc(self, method: StatsMethod, paired: bool, vs_control: bool) -> PostHoc:
        choices = posthoc_choices(method, paired, vs_control)
        chosen = self.config.posthoc
        if chosen is PostHoc.AUTO:
            return choices[0]
        if (
            chosen not in choices
            and self.config.stats_method is StatsMethod.AUTO
            and method is StatsMethod.NONPARAMETRIC
        ):
            # Auto found scores after a parametric post-hoc test was picked
            return choices[0]
        if chosen not in choices:
            allowed = ", ".join(POSTHOC_LABELS[c] for c in choices)
            raise ValueError(
                f"{POSTHOC_LABELS[chosen]} does not fit these settings; "
                f"choose one of: {allowed}."
            )
        return chosen

    # ------------------------------------------------------------------
    # Assumption checks (reported, not used to choose)
    # ------------------------------------------------------------------

    def _assumptions(self, data: _Groups, paired: bool, result: StatsResult) -> None:
        alpha = self.config.alpha
        norm: dict[str, float] = {}
        for name, values in zip(data.names, data.arrays):
            if len(values) < 3 or np.ptp(values) == 0:
                norm[name] = float("nan")
            else:
                norm[name] = float(stats.shapiro(values).pvalue)
        tested = [p for p in norm.values() if np.isfinite(p)]
        result.normality_pvalues = norm
        result.all_normal = bool(tested) and all(p >= alpha for p in tested)

        if paired:
            return
        result.variance_test = "Brown-Forsythe"
        usable = all(len(a) >= 2 for a in data.arrays) and any(
            np.ptp(a) > 0 for a in data.arrays
        )
        if usable:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                p = float(stats.levene(*data.arrays, center="median").pvalue)
        else:
            p = float("nan")
        result.variance_p = p
        result.equal_variance = bool(p >= alpha) if np.isfinite(p) else None

    # ------------------------------------------------------------------
    # Two groups
    # ------------------------------------------------------------------

    def _two_groups(
        self,
        data: _Groups,
        paired: bool,
        method: StatsMethod,
        control: str | None,
        result: StatsResult,
        notes: list[str],
    ) -> str:
        first, second = data.names
        if control == second:
            first, second = second, first
        a = data.arrays[data.index(first)]
        b = data.arrays[data.index(second)]
        test_name = _two_group_name(paired, method, self._log_ratios(paired))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if paired and method is StatsMethod.NONPARAMETRIC:
                if np.all(a == b):
                    stat, p = float("nan"), float("nan")
                    notes.append("Every pair is equal, so the test cannot run.")
                elif exact_rank_tests(self.config.analysis_version):
                    # Prism's normal approximation has a continuity correction
                    res = stats.wilcoxon(a, b, correction=True, method="approx")
                    stat, p = res.statistic, res.pvalue
                    p = _exact_or(wilcoxon_exact_p(a - b), p, result)
                else:
                    res = stats.wilcoxon(a, b)  # 1.5.0
                    stat, p = res.statistic, res.pvalue
            elif paired:
                res = stats.ttest_rel(a, b)
                stat, p = res.statistic, res.pvalue
            elif method is StatsMethod.NONPARAMETRIC:
                if exact_rank_tests(self.config.analysis_version):
                    res = stats.mannwhitneyu(a, b, alternative="two-sided",
                                             method="asymptotic", use_continuity=True)
                    stat, p = res.statistic, res.pvalue
                    p = _exact_or(mann_whitney_exact_p(a, b), p, result)
                else:
                    res = stats.mannwhitneyu(a, b, alternative="two-sided")  # 1.5.0
                    stat, p = res.statistic, res.pvalue
            else:
                res = stats.ttest_ind(
                    a, b, equal_var=method is StatsMethod.EQUAL_VARIANCE
                )
                stat, p = res.statistic, res.pvalue
        p = float(p)
        result.pairs = [
            PairResult(first, second, test_name, float(stat), p,
                       _stars(p, self.config.alpha))
        ]
        return test_name

    # ------------------------------------------------------------------
    # Three or more groups
    # ------------------------------------------------------------------

    def _omnibus(
        self,
        data: _Groups,
        paired: bool,
        method: StatsMethod,
        result: StatsResult,
        notes: list[str],
    ) -> str:
        name = _omnibus_name(paired, method)
        arrays = data.arrays
        k = len(arrays)
        stat: float = float("nan")
        p: float = float("nan")
        dfs: tuple[float, float] | None = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if paired and method is StatsMethod.NONPARAMETRIC:
                if np.ptp(np.column_stack(arrays), axis=1).any():
                    res = stats.friedmanchisquare(*arrays)
                    stat, p = float(res.statistic), float(res.pvalue)
                    if exact_rank_tests(self.config.analysis_version):
                        p = _exact_or(friedman_exact_p(np.column_stack(arrays)), p, result)
                    dfs = (k - 1, float("nan"))
            elif paired:
                rm = _rm_anova(np.column_stack(arrays))
                if rm is not None:
                    stat, df1, df2, eps, p = rm
                    dfs = (eps * df1, eps * df2)
                    result.sphericity_epsilon = eps
            elif method is StatsMethod.NONPARAMETRIC:
                if np.ptp(np.concatenate(arrays)) > 0:
                    res = stats.kruskal(*arrays)
                    stat, p = float(res.statistic), float(res.pvalue)
                    if exact_rank_tests(self.config.analysis_version):
                        p = _exact_or(kruskal_exact_p(arrays), p, result)
                    dfs = (k - 1, float("nan"))
            elif method is StatsMethod.EQUAL_VARIANCE:
                res = stats.f_oneway(*arrays)
                stat, p = float(res.statistic), float(res.pvalue)
                n_total = sum(len(a) for a in arrays)
                dfs = (k - 1, n_total - k)
            else:
                welch = _welch_anova(arrays)
                if welch is not None:
                    stat, df1, df2, p = welch
                    dfs = (df1, df2)
                else:
                    notes.append(
                        "Welch's ANOVA needs every group to vary; the comparisons "
                        "below do not depend on it."
                    )
        if not np.isfinite(p) and not notes:
            notes.append(f"{name} could not be computed for these values.")
        result.omnibus_test = name
        result.omnibus_statistic = stat
        result.omnibus_p = p
        result.omnibus_df = dfs
        return name

    def _posthocs(
        self,
        data: _Groups,
        paired: bool,
        method: StatsMethod,
        posthoc: PostHoc,
        comparisons: list[tuple[str, str]],
        result: StatsResult,
    ) -> None:
        arrays = data.arrays
        k = len(arrays)
        idx = [(data.index(a), data.index(b)) for a, b in comparisons]
        means = [float(np.mean(a)) for a in arrays]
        sizes = [len(a) for a in arrays]
        label = POSTHOC_LABELS[posthoc]
        stats_: list[float]
        ps: list[float]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if posthoc is PostHoc.DUNN and paired:
                stats_, ps = _dunn_friedman(np.column_stack(arrays), idx)
            elif posthoc is PostHoc.DUNN:
                stats_, ps = _dunn(arrays, idx)
            elif paired:
                raw = [stats.ttest_rel(arrays[i], arrays[j]) for i, j in idx]
                stats_ = [float(r.statistic) for r in raw]
                ps = _adjust([float(r.pvalue) for r in raw], posthoc)
                kind = "Ratio paired" if self._log_ratios(paired) else "Paired"
                label = f"{kind} t-test, {label}"
            elif posthoc in (PostHoc.GAMES_HOWELL, PostHoc.DUNNETT_T3):
                stats_, ps = [], []
                for i, j in idx:
                    t, df, q = _welch_pair(arrays[i], arrays[j])
                    if not np.isfinite(t):
                        stats_.append(float("nan"))
                        ps.append(float("nan"))
                    elif posthoc is PostHoc.GAMES_HOWELL:
                        stats_.append(q)
                        ps.append(float(stats.studentized_range.sf(q, k, df)))
                    else:
                        stats_.append(t)
                        # Welch df rounded to the nearest whole number, as in
                        # Dunnett's tables and GraphPad Prism.
                        ps.append(_max_modulus_p(t, len(idx), float(np.floor(df + 0.5))))
            else:
                n_total = sum(sizes)
                df_error = n_total - k
                mse = sum(float(((a - a.mean()) ** 2).sum()) for a in arrays) / df_error
                ts = [
                    (means[i] - means[j]) / np.sqrt(mse * (1 / sizes[i] + 1 / sizes[j]))
                    for i, j in idx
                ]
                if posthoc is PostHoc.TUKEY:
                    tukey = stats.tukey_hsd(*arrays)
                    stats_ = [abs(t) * np.sqrt(2.0) for t in ts]  # q
                    ps = [float(tukey.pvalue[i][j]) for i, j in idx]
                elif posthoc is PostHoc.DUNNETT:
                    c = idx[0][0]
                    weights = [np.sqrt(sizes[j] / (sizes[j] + sizes[c])) for _, j in idx]
                    stats_ = [float(t) for t in ts]
                    ps = [
                        _dunnett_p(t, weights, df_error) if np.isfinite(t) else float("nan")
                        for t in ts
                    ]
                else:  # Holm-Šídák, Bonferroni on pooled-variance t-tests
                    stats_ = [float(t) for t in ts]
                    ps = _adjust(
                        [float(2 * stats.t.sf(abs(t), df_error)) for t in ts], posthoc
                    )

        alpha = self.config.alpha
        result.pairs = [
            PairResult(a, b, label, float(s), float(p), _stars(float(p), alpha))
            for (a, b), s, p in zip(comparisons, stats_, ps, strict=True)
        ]

    # ------------------------------------------------------------------
    # Summary rows written above the comparisons table
    # ------------------------------------------------------------------

    def _summary(self, result: StatsResult, k: int, notes: list[str]) -> list[list[str]]:
        rows = [["Test", result.method]]
        if result.selection == "User":
            rows.append(["Chosen by", f"User (Auto: {result.auto_method})"])
        elif result.auto_reason:
            rows.append(["Chosen by", f"Auto ({result.auto_reason})"])
        else:
            rows.append(["Chosen by", "Auto"])
        if result.data_type:
            rows.append(["Data type", result.data_type])
        if k > 2:
            rows.append([
                "Comparisons",
                "All pairwise" if result.control_group is None
                else f"Each group vs {result.control_group}",
            ])
        if result.omnibus_test is not None:
            rows.append([result.omnibus_test, _omnibus_text(result)])
        if result.p_exact is not None:
            rows.append(["P value", _P_KIND[(k > 2, result.p_exact)]])
        if result.log_ratios:
            rows.append(["Scale", LOG_SCALE_NOTE])
        if result.paired_rows is not None:
            used = f"{result.paired_rows} used"
            if result.excluded_rows:
                used += f", {result.excluded_rows} with a missing value left out"
            rows.append(["Experiments" if result.log_ratios else "Paired rows", used])
        if result.sphericity_epsilon is not None:
            rows.append(["Geisser-Greenhouse epsilon", f"{result.sphericity_epsilon:.3f}"])
        rows.append([
            f"Normality ({result.normality_test})",
            "; ".join(
                f"{name} {_fmt_p(p)}" if np.isfinite(p) else f"{name} not tested"
                for name, p in result.normality_pvalues.items()
            ),
        ])
        if result.variance_test is not None:
            rows.append([f"Equal variances ({result.variance_test})", _fmt_p(result.variance_p)])
        if result.letters:
            rows.append([
                "Letters", "; ".join(f"{g} {s}" for g, s in result.letters.items())
            ])
            notes.append(
                "Groups that share a letter are not significantly different "
                f"({_letters_basis(result)}, P < {_fmt_alpha(self.config.alpha)})."
            )
        rows.extend(["Note", note] for note in notes)
        return rows


# ------------------------------------------------------------------
# Test helpers
# ------------------------------------------------------------------

# How a rank test's P value was found, by (3+ groups, exact)
_P_KIND = {
    (False, True): "Exact",
    (True, True): "Exact",
    (False, False): "Approximate (normal distribution)",
    (True, False): "Approximate (chi-square distribution)",
}


def _data_type_text(data_type: DataType, levels: Levels | None) -> str:
    if data_type is DataType.ORDINAL:
        return "Ordinal (set by user)"
    if data_type is DataType.CONTINUOUS:
        return "Continuous (set by user)"
    if levels is not None:
        return f"Ordinal (detected: {levels.describe()})"
    return "Continuous (detected)"


def _ordinal_tag(ordinal: bool) -> str:
    return ", ordinal" if ordinal else ""


def _design_tag(paired: bool, experiments: bool) -> str:
    return ", one experiment per row" if experiments else ", paired" if paired else ""


# How the result table names the scale when each row is one experiment
LOG_SCALE_NOTE = "Log of the ratios, matched by row (each row one experiment)"


def _log_tag(log_ratios: bool) -> str:
    return ", log ratios" if log_ratios else ""


def _logs(names: Sequence[str], arrays: list[np.ndarray]) -> list[np.ndarray]:
    """Natural logs of ratios, which must all be above 0."""
    for name, values in zip(names, arrays):
        bad = values[~(values > 0)]
        if bad.size:
            raise ValueError(
                f"{name} has a value of {bad[0]:g}. Ratios are tested "
                "on the log scale, so every value must be greater than 0."
            )
    return [np.log(values) for values in arrays]


def _exact_or(exact: float | None, approximate: float, result: StatsResult) -> float:
    """The exact P when it was computed, else the approximation; records which."""
    result.p_exact = exact is not None
    return approximate if exact is None else exact


def _two_group_name(paired: bool, method: StatsMethod, log_ratios: bool = False) -> str:
    if paired:
        return (
            "Wilcoxon signed-rank" if method is StatsMethod.NONPARAMETRIC
            else "Ratio paired t-test" if log_ratios
            else "Paired t-test"
        )
    if method is StatsMethod.NONPARAMETRIC:
        return "Mann-Whitney U"
    if method is StatsMethod.EQUAL_VARIANCE:
        return "Unpaired t-test"
    return "Welch's t-test"


def _omnibus_name(paired: bool, method: StatsMethod) -> str:
    if paired:
        return (
            "Friedman" if method is StatsMethod.NONPARAMETRIC
            else "Repeated-measures ANOVA (Geisser-Greenhouse)"
        )
    if method is StatsMethod.NONPARAMETRIC:
        return "Kruskal-Wallis"
    if method is StatsMethod.EQUAL_VARIANCE:
        return "One-way ANOVA"
    return "Welch's ANOVA"


def _omnibus_text(result: StatsResult) -> str:
    stat, p, dfs = result.omnibus_statistic, result.omnibus_p, result.omnibus_df
    if stat is None or p is None or not np.isfinite(p) or dfs is None:
        return "n/a"
    name = result.omnibus_test or ""
    if name in ("Kruskal-Wallis",):
        head = f"H({_fmt_df(dfs[0])}) = {stat:.2f}"
    elif name == "Friedman":
        head = f"Q({_fmt_df(dfs[0])}) = {stat:.2f}"
    else:
        head = f"F({_fmt_df(dfs[0])}, {_fmt_df(dfs[1])}) = {stat:.2f}"
    return f"{head}, {_fmt_p(p)}"


def _fmt_alpha(alpha: float) -> str:
    return f"{alpha:g}"


def _letter_ranking(arrays: list[np.ndarray], paired: bool, parametric: bool) -> list[float]:
    """What ranks the groups for letters: means, or mean ranks for rank tests."""
    if parametric:
        return [float(np.mean(a)) for a in arrays]
    if paired:
        ranks = stats.rankdata(np.column_stack(arrays), axis=1)
        return [float(v) for v in ranks.mean(axis=0)]
    ranks = stats.rankdata(np.concatenate(arrays))
    ends = np.cumsum([len(a) for a in arrays])
    return [float(np.mean(part)) for part in np.split(ranks, ends[:-1])]


def _letters_basis(result: StatsResult) -> str:
    """The comparisons the letters come from, for the note under the table."""
    if result.pairs and result.omnibus_test is None:
        return result.pairs[0].test_name  # two groups: the test itself
    return result.method.split(" + ")[-1] if result.method else "pairwise comparisons"


def _comparison_set(names: list[str], control: str | None) -> list[tuple[str, str]]:
    if control is None:
        return list(combinations(names, 2))
    return [(control, g) for g in names if g != control]


def _welch_anova(arrays: list[np.ndarray]) -> tuple[float, float, float, float] | None:
    """Welch's one-way ANOVA; None when a group has no spread."""
    n = np.array([len(a) for a in arrays], dtype=float)
    v = np.array([np.var(a, ddof=1) if len(a) > 1 else 0.0 for a in arrays])
    if np.any(n < 2) or np.any(v <= 0):
        return None
    m = np.array([np.mean(a) for a in arrays])
    k = len(arrays)
    w = n / v
    total = w.sum()
    weighted_mean = (w * m).sum() / total
    between = (w * (m - weighted_mean) ** 2).sum() / (k - 1)
    lam = ((1 - w / total) ** 2 / (n - 1)).sum()
    f = between / (1 + 2 * (k - 2) / (k**2 - 1) * lam)
    df2 = (k**2 - 1) / (3 * lam)
    return float(f), float(k - 1), float(df2), float(stats.f.sf(f, k - 1, df2))


def _welch_pair(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Welch t, its degrees of freedom, and the matching studentized range q."""
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    se2 = va + vb
    if se2 <= 0:
        return float("nan"), float("nan"), float("nan")
    t = (np.mean(a) - np.mean(b)) / np.sqrt(se2)
    df = se2**2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    return float(t), float(df), float(abs(t) * np.sqrt(2.0))


def _rm_anova(x: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """One-way repeated-measures ANOVA with the Geisser-Greenhouse correction.

    *x* is subjects × conditions with no missing values. Returns F, the
    uncorrected degrees of freedom, epsilon and the corrected p-value.
    """
    n, k = x.shape
    grand = x.mean()
    ss_cond = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_subj = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_err = ((x - grand) ** 2).sum() - ss_cond - ss_subj
    df1, df2 = k - 1, (k - 1) * (n - 1)
    if ss_err <= 1e-12 * max(((x - grand) ** 2).sum(), 1e-300):
        return None
    f = (ss_cond / df1) / (ss_err / df2)
    centre = np.eye(k) - 1.0 / k
    s = centre @ np.cov(x, rowvar=False) @ centre
    eps = float(np.trace(s) ** 2 / ((k - 1) * np.trace(s @ s)))
    eps = min(1.0, max(1.0 / (k - 1), eps))
    p = float(stats.f.sf(f, eps * df1, eps * df2))
    return float(f), float(df1), float(df2), eps, p


def _dunn(
    arrays: list[np.ndarray], idx: list[tuple[int, int]]
) -> tuple[list[float], list[float]]:
    """Dunn's test after Kruskal-Wallis, Bonferroni over the comparisons made."""
    values = np.concatenate(arrays)
    ranks = stats.rankdata(values)
    sizes = [len(a) for a in arrays]
    bounds = np.cumsum([0, *sizes])
    mean_ranks = [ranks[bounds[g]:bounds[g + 1]].mean() for g in range(len(arrays))]
    n = len(values)
    _, ties = np.unique(values, return_counts=True)
    tie_term = float((ties**3 - ties).sum()) / (12.0 * (n - 1))
    zs, raw = [], []
    for i, j in idx:
        var = (n * (n + 1) / 12.0 - tie_term) * (1 / sizes[i] + 1 / sizes[j])
        z = (mean_ranks[i] - mean_ranks[j]) / np.sqrt(var) if var > 0 else float("nan")
        zs.append(float(z))
        raw.append(float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan"))
    return zs, _adjust(raw, PostHoc.BONFERRONI)


def _dunn_friedman(
    x: np.ndarray, idx: list[tuple[int, int]]
) -> tuple[list[float], list[float]]:
    """Dunn's test after Friedman (within-row ranks), Bonferroni-corrected."""
    n, k = x.shape
    mean_ranks = stats.rankdata(x, axis=1).mean(axis=0)
    se = np.sqrt(k * (k + 1) / (6.0 * n))
    zs = [float((mean_ranks[i] - mean_ranks[j]) / se) for i, j in idx]
    raw = [float(2 * stats.norm.sf(abs(z))) for z in zs]
    return zs, _adjust(raw, PostHoc.BONFERRONI)
