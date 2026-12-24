"""Two factors: a labeled table analysed as clusters of series (from 1.8).

The table has a label column (the row factor: rows with the same label are
replicates) and one column per level of the column factor. Drawn as a
grouped chart, each row level is a cluster and each column a series.

Two analyses:

* Two-way ANOVA with interaction, Type III sums of squares (as GraphPad
  Prism and SPSS; the cells may differ in size). The series are compared
  within each cluster with the model's pooled error, one family of
  comparisons per cluster. With two series a cluster holds a single
  comparison, so all clusters together are one family (Šídák; Prism does
  the same). Clusters are compared through their estimated marginal means
  (the mean of the cluster's cell means), Tukey.
* Each cluster on its own: the one-way analysis of ``StatsEngine`` per
  cluster, for tables whose clusters are separate experiments (the targets
  of a Western blot or qPCR), where a pooled error does not fit.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    POSTHOC_LABELS,
    AnnotationFormat,
    ComparisonMode,
    DataType,
    ExperimentPreset,
    GroupedStats,
    PostHoc,
    PrismConfig,
    StatsMethod,
    detects_ordinal,
    matched_wb_rows,
    posthoc_choices,
)
from .control import find_control_group
from .data_type import Levels, ordinal_levels
from .letters import compact_letters, means_order
from .stats_engine import (
    LOG_SCALE_NOTE,
    PairResult,
    StatsEngine,
    StatsResult,
    _adjust,
    _dunnett_p,
    _fmt_alpha,
    _fmt_df,
    _fmt_p,
    _stars,
    own_control_caution,
)

__all__ = [
    "ClusterComparisons",
    "Effect",
    "GroupedResult",
    "analyze_grouped",
    "cluster_frames",
    "grouped_frame",
    "resolve_mode",
    "swap_factors",
    "with_swap",
]

# Names of the two factors when the table gives none: the label column's
# header names the rows; the data columns are "groups" as everywhere else.
LABEL_COLUMN_DEFAULT = "Row"
COLUMN_FACTOR = "Group"
INTERACTION = "Interaction"


@dataclass
class Effect:
    """One row of the ANOVA table."""

    source: str
    ss: float
    df: float
    ms: float
    f: float = float("nan")
    p: float = float("nan")
    partial_eta2: float = float("nan")


@dataclass
class ClusterComparisons:
    """The comparisons of the series within one cluster."""

    name: str
    pairs: list[PairResult] = field(default_factory=list)
    letters: dict[str, str] = field(default_factory=dict)
    # Each cluster on its own: what ran in this cluster, and its summary rows
    method: str = ""
    summary: list[list[str]] = field(default_factory=list)


@dataclass
class GroupedResult:
    """Statistics of a grouped chart; kept in ``StatsResult.grouped``."""

    mode: str  # "two_way" or "per_cluster"
    cluster_factor: str  # what the clusters are levels of, e.g. "Time"
    series_factor: str
    clusters: list[str]
    series: list[str]
    within: list[ClusterComparisons]
    # Two-way ANOVA only
    effects: list[Effect] = field(default_factory=list)
    residual: Effect | None = None
    between: list[PairResult] = field(default_factory=list)  # cluster vs cluster
    between_letters: dict[str, str] = field(default_factory=dict)  # uppercase
    cell_sizes: list[list[int]] = field(default_factory=list)  # [cluster][series]

    def cluster(self, name: str) -> ClusterComparisons:
        for item in self.within:
            if item.name == name:
                return item
        raise KeyError(name)

    def within_table(self) -> pd.DataFrame:
        """Every within-cluster comparison, one row each."""
        rows = [
            {
                self.cluster_factor: item.name,
                "Group A": pair.group_a,
                "Group B": pair.group_b,
                "Test": pair.test_name,
                "Statistic": pair.statistic,
                "p-value": pair.p_value,
                "Significance": pair.stars,
            }
            for item in self.within
            for pair in item.pairs
        ]
        columns = [
            self.cluster_factor, "Group A", "Group B", "Test", "Statistic",
            "p-value", "Significance",
        ]
        return pd.DataFrame(rows, columns=columns)

    def anova_table(self) -> pd.DataFrame:
        """Source, SS, DF, MS, F, P value, partial eta squared."""
        rows = [
            {
                "Source": e.source, "SS": e.ss, "DF": e.df, "MS": e.ms, "F": e.f,
                "p-value": e.p, "Partial eta squared": e.partial_eta2,
            }
            for e in [*self.effects, *([self.residual] if self.residual else [])]
        ]
        columns = ["Source", "SS", "DF", "MS", "F", "p-value", "Partial eta squared"]
        return pd.DataFrame(rows, columns=columns)

    def between_table(self) -> pd.DataFrame:
        rows = [
            {
                "Group A": pair.group_a, "Group B": pair.group_b, "Test": pair.test_name,
                "Statistic": pair.statistic, "p-value": pair.p_value,
                "Significance": pair.stars,
            }
            for pair in self.between
        ]
        columns = ["Group A", "Group B", "Test", "Statistic", "p-value", "Significance"]
        return pd.DataFrame(rows, columns=columns)

    # -- storage with a figure ------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        def pairs(items: list[PairResult]) -> list[dict[str, Any]]:
            return [
                {
                    "group_a": p.group_a, "group_b": p.group_b, "test_name": p.test_name,
                    "statistic": _number(p.statistic), "p_value": _number(p.p_value),
                    "stars": p.stars,
                }
                for p in items
            ]

        def effect(e: Effect) -> dict[str, Any]:
            return {
                "source": e.source, "ss": _number(e.ss), "df": _number(e.df),
                "ms": _number(e.ms), "f": _number(e.f), "p": _number(e.p),
                "partial_eta2": _number(e.partial_eta2),
            }

        return {
            "mode": self.mode,
            "cluster_factor": self.cluster_factor,
            "series_factor": self.series_factor,
            "clusters": list(self.clusters),
            "series": list(self.series),
            "within": [
                {
                    "name": item.name, "pairs": pairs(item.pairs),
                    "letters": dict(item.letters), "method": item.method,
                    "summary": [list(row) for row in item.summary],
                }
                for item in self.within
            ],
            "effects": [effect(e) for e in self.effects],
            "residual": None if self.residual is None else effect(self.residual),
            "between": pairs(self.between),
            "between_letters": dict(self.between_letters),
            "cell_sizes": [list(row) for row in self.cell_sizes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GroupedResult:
        def pairs(items: list[dict[str, Any]]) -> list[PairResult]:
            return [
                PairResult(
                    p["group_a"], p["group_b"], p["test_name"],
                    _restore(p["statistic"]), _restore(p["p_value"]), p["stars"],
                )
                for p in items
            ]

        def effect(e: dict[str, Any]) -> Effect:
            return Effect(
                e["source"], _restore(e["ss"]), _restore(e["df"]), _restore(e["ms"]),
                _restore(e["f"]), _restore(e["p"]), _restore(e["partial_eta2"]),
            )

        return cls(
            mode=data["mode"],
            cluster_factor=data["cluster_factor"],
            series_factor=data["series_factor"],
            clusters=list(data["clusters"]),
            series=list(data["series"]),
            within=[
                ClusterComparisons(
                    item["name"], pairs(item["pairs"]), dict(item["letters"]),
                    item.get("method", ""), [list(row) for row in item.get("summary", [])],
                )
                for item in data["within"]
            ],
            effects=[effect(e) for e in data.get("effects", [])],
            residual=None if data.get("residual") is None else effect(data["residual"]),
            between=pairs(data.get("between", [])),
            between_letters=dict(data.get("between_letters", {})),
            cell_sizes=[list(row) for row in data.get("cell_sizes", [])],
        )


def _number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _restore(value: float | None) -> float:
    return float("nan") if value is None else float(value)


# ------------------------------------------------------------------
# The table
# ------------------------------------------------------------------

def grouped_frame(
    labels: Sequence[Any], frame: pd.DataFrame, label_name: str = ""
) -> pd.DataFrame:
    """One table for a grouped chart: the label column, then the series.

    This is what a grouped figure is drawn from and stored with.
    """
    name = str(label_name).strip() or LABEL_COLUMN_DEFAULT
    if name in map(str, frame.columns) or name == COLUMN_FACTOR:
        name = LABEL_COLUMN_DEFAULT
    if len(labels) != len(frame):
        raise ValueError("Every data row needs a label in the first column.")
    out = frame.reset_index(drop=True).copy()
    out.insert(0, name, [str(label).strip() for label in labels])
    return out


def swap_factors(table: pd.DataFrame) -> pd.DataFrame:
    """The same values with rows and columns trading places.

    Each series becomes a cluster and each cluster a series; replicate
    order within a cell is kept. The label column is named after the
    column factor ("Group"); the series are then the levels of what the
    label column held (see :func:`with_swap`).
    """
    series = [str(c) for c in table.columns[1:]]
    clusters = list(dict.fromkeys(table.iloc[:, 0].astype(str)))
    # A missing value keeps its place, so that row r of a cluster is the same
    # replicate in every series (paired data are matched by row).
    cells = {
        (c, s): table.loc[table.iloc[:, 0].astype(str) == c, table.columns[i + 1]]
        .to_numpy(dtype=float)
        for c in clusters for i, s in enumerate(series)
    }
    rows: list[list[Any]] = []
    for s in series:
        depth = max(len(cells[c, s]) for c in clusters)
        for r in range(depth):
            row = [cells[c, s][r] if r < len(cells[c, s]) else np.nan for c in clusters]
            if not np.isnan(row).all():
                rows.append([s, *row])
    return pd.DataFrame(rows, columns=pd.Index([COLUMN_FACTOR, *clusters], dtype=object))


def cluster_frames(table: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """(cluster, wide frame of its series) in the table's order.

    Rows stay as they are in the table: a missing value leaves a gap rather
    than moving the values below it up, because a paired analysis matches
    the series of a cluster row by row. Only rows with no value at all go.
    """
    labels = table.iloc[:, 0].astype(str)
    out = []
    for name in dict.fromkeys(labels):
        part = table.loc[labels == name, table.columns[1:]].astype(float)
        part = part.dropna(how="all").reset_index(drop=True)
        part.columns = [str(c) for c in part.columns]
        out.append((name, part))
    return out


# ------------------------------------------------------------------
# Analysis
# ------------------------------------------------------------------

# The single-step correction of a two-series table; not a choice in the
# settings, so it has no ``PostHoc`` member.
SIDAK_LABEL = "Šídák"


def resolve_mode(config: PrismConfig) -> GroupedStats:
    """Two-way ANOVA, unless the clusters are a preset's separate targets."""
    if config.grouped_stats is not GroupedStats.AUTO:
        return config.grouped_stats
    separate = config.experiment_preset in (ExperimentPreset.WB, ExperimentPreset.QPCR)
    return GroupedStats.PER_CLUSTER if separate else GroupedStats.TWO_WAY


def analyze_grouped(
    table: pd.DataFrame, config: PrismConfig | None = None, series_factor: str = COLUMN_FACTOR
) -> StatsResult:
    """Analyse a grouped table (see :func:`grouped_frame`).

    The label column's header names the factor of the clusters;
    *series_factor* names the factor of the data columns. Returns a
    ``StatsResult`` whose ``grouped`` holds the comparisons; ``pairs``
    stays empty because a pair belongs to a cluster.
    """
    cfg = config or PrismConfig()
    frames = cluster_frames(table)
    clusters = [name for name, _ in frames]
    series = [str(c) for c in table.columns[1:]]
    if len(clusters) < 2:
        raise ValueError(
            "A grouped chart needs at least 2 different labels in the first column."
        )
    if len(series) < 2:
        raise ValueError("A grouped chart needs at least 2 data columns.")
    if len(set(series)) != len(series):
        raise ValueError("Column names must be unique.")
    mode = resolve_mode(cfg)
    factors = (str(table.columns[0]), series_factor)
    if mode is GroupedStats.PER_CLUSTER:
        return _per_cluster(frames, series, factors, cfg)
    return _two_way(frames, series, factors, cfg)


def _control(cfg: PrismConfig, series: list[str]) -> str | None:
    """The series every other is compared with in each cluster, or None."""
    if cfg.annotation_format is AnnotationFormat.LETTERS:
        if cfg.comparisons is ComparisonMode.VS_CONTROL:
            raise ValueError(
                "Letters need every pair compared; choose All pairs (or Auto) "
                "under Comparisons, or stars instead of letters."
            )
        return None
    if cfg.comparisons is ComparisonMode.ALL_PAIRS:
        return None
    if cfg.comparisons is ComparisonMode.VS_CONTROL:
        if cfg.control_group not in series:
            raise ValueError(
                f"Control group '{cfg.control_group}' is not one of the data columns."
            )
        return cfg.control_group
    for name in (cfg.control_group, cfg.preset_control_group):
        if name and name in series:
            return name
    return find_control_group(series)


def _per_cluster(
    frames: list[tuple[str, pd.DataFrame]], series: list[str], factors: tuple[str, str],
    cfg: PrismConfig,
) -> StatsResult:
    factor, series_factor = factors
    within = []
    first: StatsResult | None = None
    matched_rows: set[int | None] = set()
    excluded = 0
    cautions: list[str] = []
    for name, frame in frames:
        try:
            result = StatsEngine(cfg).analyze(frame)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        first = first or result
        matched_rows.add(result.paired_rows)
        excluded += result.excluded_rows
        cautions += [f"{name}: {text}" for text in result.cautions]
        within.append(ClusterComparisons(
            name, result.pairs, result.letters, result.method, result.summary,
        ))
    assert first is not None
    methods = list(dict.fromkeys(item.method for item in within))
    method = methods[0] if len(methods) == 1 else "; ".join(methods)
    grouped = GroupedResult(
        "per_cluster", factor, series_factor, [n for n, _ in frames], series, within,
        cell_sizes=[[int(frame[s].notna().sum()) for s in series] for _, frame in frames],
    )
    notes = [
        f"Each {factor} is analysed on its own ({len(frames)} analyses); "
        "nothing is compared between them."
    ]
    if any(item.letters for item in within):
        notes.append(
            f"Within each {factor}, groups that share a letter are not significantly "
            f"different (P < {_fmt_alpha(cfg.alpha)})."
        )
    design = ""
    summary = [["Test", f"{method}, in each {factor} separately"]]
    if first.log_ratios:
        design = ", one experiment per row, log ratios"
        summary.append(["Scale", LOG_SCALE_NOTE])
    return StatsResult(
        decision_path=(f"{first.selection}: {len(frames)} clusters, each on its own{design} "
                       f"→ {method}"),
        normality_test=first.normality_test,
        selection=first.selection,
        method=method,
        auto_method=first.auto_method,
        control_group=first.control_group,
        summary=[*summary, *(["Note", note] for note in notes)],
        grouped=grouped,
        # One number only when every cluster used as many rows
        paired_rows=matched_rows.pop() if len(matched_rows) == 1 else None,
        excluded_rows=excluded,
        log_ratios=first.log_ratios,
        cautions=cautions,
    )


def _two_way(
    frames: list[tuple[str, pd.DataFrame]], series: list[str], factors: tuple[str, str],
    cfg: PrismConfig,
) -> StatsResult:
    factor, series_factor = factors
    if matched_wb_rows(cfg):
        raise ValueError(
            "Two-way ANOVA here is not for one experiment per row. Set Statistics "
            "to Each cluster separately."
        )
    if cfg.paired:
        raise ValueError(
            "Two-way ANOVA here is for unpaired data; repeated measures are not "
            "supported. Untick Paired, or analyse each cluster separately."
        )
    if cfg.stats_method in (StatsMethod.NONPARAMETRIC, StatsMethod.WELCH):
        raise ValueError(
            "Two-way ANOVA has no rank or unequal-variance version. Set Test to "
            "Auto, or analyse each cluster separately."
        )
    if cfg.data_type is DataType.ORDINAL:
        raise ValueError(
            "Two-way ANOVA does not fit ordinal data (scores). Analyse each "
            "cluster separately to use the rank tests."
        )
    clusters = [name for name, _ in frames]
    cells = [
        [frame[s].dropna().to_numpy(dtype=float) for s in series] for _, frame in frames
    ]
    sizes = [[len(cell) for cell in row] for row in cells]
    thin = [
        f"{clusters[i]} / {series[j]} ({sizes[i][j]})"
        for i in range(len(clusters)) for j in range(len(series)) if sizes[i][j] < 2
    ]
    if thin:
        raise ValueError(
            "Two-way ANOVA needs at least 2 values in every cell. Too few in: "
            + ", ".join(thin) + "."
        )

    control = _control(cfg, series)
    posthoc = _posthoc(cfg, control is not None)
    label = POSTHOC_LABELS[posthoc]
    # Two series: a cluster holds one comparison, and a family of one corrects
    # nothing. The comparisons of all clusters are then one family, corrected
    # with Šídák unless Holm-Šídák or Bonferroni was chosen (as Prism does).
    across = len(series) == 2
    stepwise = posthoc in (PostHoc.HOLM_SIDAK, PostHoc.BONFERRONI)
    if across and not stepwise:
        label = SIDAK_LABEL

    effects, residual = _type3(cells, factors)
    mse, df_error = residual.ms, residual.df
    if not mse > 0:
        raise ValueError(
            "Two-way ANOVA needs some spread within the cells: every cell holds "
            "the same value repeated."
        )
    means = [[float(cell.mean()) for cell in row] for row in cells]

    # Series within each cluster: pooled error, one family per cluster.
    pair_names = (
        list(combinations(series, 2)) if control is None
        else [(control, s) for s in series if s != control]
    )
    index = {name: j for j, name in enumerate(series)}
    letters = cfg.annotation_format is AnnotationFormat.LETTERS
    all_ts = [
        [
            (means[i][index[a]] - means[i][index[b]])
            / np.sqrt(mse * (1 / sizes[i][index[a]] + 1 / sizes[i][index[b]]))
            for a, b in pair_names
        ]
        for i in range(len(clusters))
    ]
    family: list[float] = []
    if across:
        raw = [float(2 * stats.t.sf(abs(ts[0]), df_error)) for ts in all_ts]
        family = (
            _adjust(raw, posthoc) if stepwise
            else [1.0 if p >= 1 else float(-np.expm1(len(raw) * np.log1p(-p))) for p in raw]
        )
    within = []
    for i, cluster in enumerate(clusters):
        ts = all_ts[i]
        if across:
            stats_ = [float(ts[0])]
            ps = [family[i]]
        elif posthoc is PostHoc.TUKEY:
            stats_ = [abs(t) * np.sqrt(2.0) for t in ts]  # q
            ps = [float(stats.studentized_range.sf(q, len(series), df_error)) for q in stats_]
        elif posthoc is PostHoc.DUNNETT:
            c = index[control] if control is not None else 0
            weights = [
                np.sqrt(sizes[i][index[b]] / (sizes[i][index[b]] + sizes[i][c]))
                for _, b in pair_names
            ]
            stats_ = [float(t) for t in ts]
            ps = [_dunnett_p(t, weights, df_error) for t in ts]
        else:  # Holm-Šídák, Bonferroni on t-tests with the pooled error
            stats_ = [float(t) for t in ts]
            ps = _adjust([float(2 * stats.t.sf(abs(t), df_error)) for t in ts], posthoc)
        pairs = [
            PairResult(a, b, label, float(s), float(p), _stars(float(p), cfg.alpha))
            for (a, b), s, p in zip(pair_names, stats_, ps, strict=True)
        ]
        marks: dict[str, str] = {}
        if letters:
            ranked = means_order(dict(zip(series, means[i], strict=True)))
            found = compact_letters(
                ranked, ((p.group_a, p.group_b) for p in pairs if p.p_value < cfg.alpha)
            )
            marks = {name: found[name] for name in series}
        within.append(ClusterComparisons(cluster, pairs, marks))

    # Clusters: estimated marginal means (the mean of the cell means), Tukey.
    n_series = len(series)
    marginal = [float(np.mean(row)) for row in means]
    spread = [sum(1 / n for n in row) / n_series**2 for row in sizes]
    between = []
    for a, b in combinations(range(len(clusters)), 2):
        q = abs(marginal[a] - marginal[b]) / np.sqrt(mse * (spread[a] + spread[b])) * np.sqrt(2.0)
        p = float(stats.studentized_range.sf(q, len(clusters), df_error))
        between.append(
            PairResult(clusters[a], clusters[b], "Tukey", float(q), p, _stars(p, cfg.alpha))
        )
    ranked = means_order(dict(zip(clusters, marginal, strict=True)))
    found = compact_letters(
        ranked, ((p.group_a, p.group_b) for p in between if p.p_value < cfg.alpha),
        uppercase=True,
    )
    between_letters = {name: found[name] for name in clusters}

    grouped = GroupedResult(
        "two_way", factor, series_factor, clusters, series, within,
        effects=effects, residual=residual, between=between,
        between_letters=between_letters, cell_sizes=sizes,
    )

    # Assumptions, reported and not used to choose
    residuals = np.concatenate([cell - cell.mean() for row in cells for cell in row])
    normal_p = (
        float(stats.shapiro(residuals).pvalue)
        if len(residuals) >= 3 and np.ptp(residuals) > 0 else float("nan")
    )
    flat = [cell for row in cells for cell in row]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        variance_p = float(stats.levene(*flat, center="median").pvalue)

    user = cfg.posthoc is not PostHoc.AUTO or cfg.stats_method is not StatsMethod.AUTO
    selection = "User" if user else "Auto"
    method = f"Two-way ANOVA + {label}"
    target = f" vs {control}" if control is not None else ""
    interaction = effects[2]
    result = StatsResult(
        decision_path=(
            f"{selection}: {len(clusters)} × {n_series} → Two-way ANOVA → "
            f"{label}{target} within each {factor}"
            + (", all as one family" if across else "")
        ),
        normality_test="Shapiro-Wilk",
        normality_pvalues={"Residuals": normal_p},
        all_normal=bool(np.isfinite(normal_p) and normal_p >= cfg.alpha),
        variance_test="Brown-Forsythe",
        variance_p=variance_p,
        equal_variance=bool(variance_p >= cfg.alpha) if np.isfinite(variance_p) else None,
        omnibus_test="Two-way ANOVA",
        omnibus_statistic=interaction.f,
        omnibus_p=interaction.p,
        omnibus_df=(interaction.df, df_error),
        selection=selection,
        method=method,
        auto_method="Two-way ANOVA + " + (
            SIDAK_LABEL if across else POSTHOC_LABELS[_auto_posthoc(control is not None)]
        ),
        control_group=control,
        grouped=grouped,
    )
    # Scores that Auto-detect finds are analysed as the user asked, and said
    # so, as when a parametric test is chosen for them in a one-way analysis.
    levels = (
        ordinal_levels(flat)
        if cfg.data_type is DataType.AUTO and detects_ordinal(cfg.analysis_version)
        else None
    )
    if levels is None:
        result.cautions = own_control_caution(
            series, [np.concatenate([row[j] for row in cells]) for j in range(n_series)],
            advice=f"analyse each {factor} separately with Paired, or One experiment per "
            "row for a Western blot",
        )
    result.summary = _summary(result, grouped, cfg, label, levels)
    return result


def _auto_posthoc(vs_control: bool) -> PostHoc:
    return posthoc_choices(StatsMethod.EQUAL_VARIANCE, False, vs_control)[0]


def _posthoc(cfg: PrismConfig, vs_control: bool) -> PostHoc:
    choices = posthoc_choices(StatsMethod.EQUAL_VARIANCE, False, vs_control)
    if cfg.posthoc is PostHoc.AUTO:
        return choices[0]
    if cfg.posthoc not in choices:
        allowed = ", ".join(POSTHOC_LABELS[c] for c in choices)
        raise ValueError(
            f"{POSTHOC_LABELS[cfg.posthoc]} does not fit a two-way ANOVA with these "
            f"comparisons; choose one of: {allowed}."
        )
    return cfg.posthoc


def _effect_codes(levels: np.ndarray, count: int) -> np.ndarray:
    """Sum-to-zero columns for a factor with *count* levels."""
    codes = np.zeros((len(levels), count - 1))
    for level in range(count - 1):
        codes[levels == level, level] = 1.0
    codes[levels == count - 1, :] = -1.0
    return codes


def _rss(design: np.ndarray, y: np.ndarray) -> float:
    solution = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(((y - design @ solution) ** 2).sum())


def _type3(
    cells: list[list[np.ndarray]], factors: tuple[str, str]
) -> tuple[list[Effect], Effect]:
    """Rows, columns and interaction, each tested after the other two.

    Type III: the sum of squares of an effect is what the residual sum of
    squares grows by when its sum-to-zero columns leave the full model.
    """
    n_rows, n_cols = len(cells), len(cells[0])
    y = np.concatenate([cell for row in cells for cell in row])
    row_of = np.concatenate([
        np.full(len(cell), i) for i, row in enumerate(cells) for cell in row
    ])
    col_of = np.concatenate([
        np.full(len(cell), j) for row in cells for j, cell in enumerate(row)
    ])
    a = _effect_codes(row_of, n_rows)
    b = _effect_codes(col_of, n_cols)
    ab = np.column_stack([a[:, i] * b[:, j] for i in range(a.shape[1]) for j in range(b.shape[1])])
    one = np.ones((len(y), 1))
    full = _rss(np.column_stack([one, a, b, ab]), y)
    df_error = float(len(y) - n_rows * n_cols)
    mse = full / df_error
    effects = []
    for source, reduced, df in (
        (factors[0], [one, b, ab], n_rows - 1),
        (factors[1], [one, a, ab], n_cols - 1),
        (INTERACTION, [one, a, b], (n_rows - 1) * (n_cols - 1)),
    ):
        ss = max(_rss(np.column_stack(reduced), y) - full, 0.0)
        ms = ss / df
        f = ms / mse if mse > 0 else float("nan")
        p = float(stats.f.sf(f, df, df_error)) if np.isfinite(f) else float("nan")
        eta = ss / (ss + full) if ss + full > 0 else float("nan")
        effects.append(Effect(source, ss, float(df), ms, float(f), p, float(eta)))
    return effects, Effect("Residual", full, df_error, mse)


def _summary(
    result: StatsResult, grouped: GroupedResult, cfg: PrismConfig, label: str,
    levels: Levels | None = None,
) -> list[list[str]]:
    factor = grouped.cluster_factor
    rows = [["Test", result.method]]
    rows.append([
        "Chosen by",
        "Auto" if result.selection == "Auto" else f"User (Auto: {result.auto_method})",
    ])
    rows.append(["Sums of squares", "Type III"])
    assert grouped.residual is not None
    for effect in grouped.effects:
        rows.append([
            effect.source,
            f"F({_fmt_df(effect.df)}, {_fmt_df(grouped.residual.df)}) = {effect.f:.2f}, "
            f"{_fmt_p(effect.p)}, partial eta squared = {effect.partial_eta2:.3f}",
        ])
    rows.append([
        "Comparisons",
        (
            "All pairwise" if result.control_group is None
            else f"Each group vs {result.control_group}"
        )
        + f", within each {factor}: pooled error, "
        + (
            f"the {len(grouped.clusters)} comparisons as one family ({label})"
            if len(grouped.series) == 2 else f"one family per {factor} ({label})"
        ),
    ])
    rows.append([
        f"Between {factor} levels",
        "Estimated marginal means, all pairwise (Tukey)",
    ])
    sizes = sorted({n for row in grouped.cell_sizes for n in row})
    rows.append([
        "Values per cell",
        str(sizes[0]) if len(sizes) == 1 else f"{sizes[0]} to {sizes[-1]} (unbalanced)",
    ])
    rows.append(["Normality of residuals (Shapiro-Wilk)",
                 _fmt_p(result.normality_pvalues["Residuals"])])
    rows.append([f"Equal variances ({result.variance_test})", _fmt_p(result.variance_p)])
    notes = list(result.cautions)
    if levels is not None:
        notes.append(
            f"These values look like scores ({levels.describe()}). Two-way ANOVA "
            f"treats them as measurements; analyse each {factor} separately to use "
            "the rank tests."
        )
    if len(grouped.series) == 2:
        notes.append(
            f"Two groups give one comparison in each {factor}, so the comparisons of "
            f"all {len(grouped.clusters)} {factor} levels are corrected together as one "
            "family (as GraphPad Prism does)."
        )
    if any(item.letters for item in grouped.within):
        notes.append(
            f"Lowercase letters: within each {factor}, groups that share a letter are "
            f"not significantly different ({label}, P < {_fmt_alpha(cfg.alpha)})."
        )
    if cfg.cluster_letters:
        notes.append(
            f"Uppercase letters: {factor} levels that share a letter are not "
            f"significantly different (Tukey on estimated marginal means, "
            f"P < {_fmt_alpha(cfg.alpha)})."
        )
    interaction = grouped.effects[2]
    if np.isfinite(interaction.p) and interaction.p < cfg.alpha:
        notes.append(
            "The interaction is significant: the difference between groups depends "
            f"on the {factor}, so read comparisons between {factor} levels "
            "(marginal means) with care."
        )
    return rows + [["Note", note] for note in notes]


def with_swap(table: pd.DataFrame, config: PrismConfig) -> tuple[pd.DataFrame, str]:
    """The table as analysed and drawn, and the name of its series factor.

    With ``swap_factors`` the data columns become the clusters and the
    labels the series.
    """
    if config.swap_factors:
        return swap_factors(table), str(table.columns[0])
    return table, COLUMN_FACTOR
