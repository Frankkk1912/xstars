"""IF/IHC SuperPlot tables: biological replicates nested in groups.

The official layout is wide, like a Prism nested table:

- row 1: group names (merged cells are filled forward)
- row 2: biological replicate IDs
- later rows: technical measurements of that biological replicate

A long table (Group, Bio, optional Tech, Value) is also read. The user's
sheet is never rewritten. Technical measurements are averaged (or the
median is taken) inside each biological replicate; *n* is the number of
biological replicates. The nested model is optional and is never chosen
automatically.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    POSTHOC_LABELS,
    AnnotationFormat,
    ComparisonMode,
    ExperimentPreset,
    PostHoc,
    PrismConfig,
    StatsMethod,
    SuperplotTest,
    TechAggregate,
    posthoc_choices,
)
from .letters import compact_letters, means_order
from .stats_engine import (
    PairResult,
    StatsEngine,
    StatsResult,
    _adjust,
    _dunnett_p,
    _stars,
)

GROUP_HEADERS = frozenset({
    "group", "groups", "组", "treatment", "处理",
})
BIO_HEADERS = frozenset({
    "bio", "biological replicate", "biological replicates",
    "生物学重复",
})
TECH_HEADERS = frozenset({
    "tech", "technical replicate", "technical replicates",
    "技术重复", "field", "fov", "视野",
})
VALUE_HEADERS = frozenset({
    "value", "values", "数值", "measurement", "measurements",
})

NESTED_HINT = (
    "Technical replicates are missing or very unequal. "
    "A nested model uses every measurement; choose Nested if that is the planned test. "
    "The current test still averages technical replicates first."
)
UNEQUAL_RATIO = 2.0


def _sample_units(config: PrismConfig | None) -> bool:
    """Migration sample averaging reuses this table; the IDs are samples."""
    return (
        config is not None
        and config.experiment_preset is ExperimentPreset.MIGRATION
        and config.preset_aggregate_by_sample
    )


def _unit_words(config: PrismConfig | None) -> tuple[str, str]:
    if _sample_units(config):
        return "sample", "samples"
    return "biological replicate", "biological replicates"


def _id_label(config: PrismConfig | None) -> str:
    singular, _ = _unit_words(config)
    return f"{singular} ID"


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def _text(value: Any) -> str:
    if _blank(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or _blank(value):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _header_key(value: Any) -> str:
    return _text(value).lower()


def _match_header(headers: Sequence[str], names: frozenset[str], chosen: str) -> int | None:
    if chosen:
        wanted = chosen.strip().lower()
        for index, header in enumerate(headers):
            if header.lower() == wanted:
                return index
        raise ValueError(f"Column {chosen!r} is not in the table.")
    for index, header in enumerate(headers):
        if header.lower() in names:
            return index
    return None


@dataclass
class BioReplicate:
    """One biological replicate and its technical measurements."""

    bio_id: str
    values: list[float] = field(default_factory=list)
    tech_ids: list[str] = field(default_factory=list)
    n_blank: int = 0  # blank technical cells recorded for this replicate

    def aggregate(self, how: TechAggregate) -> float:
        array = np.asarray(self.values, dtype=float)
        if how is TechAggregate.MEDIAN:
            return float(np.median(array))
        return float(np.mean(array))


@dataclass
class SuperplotTable:
    """Parsed nested table, still in the order the groups and IDs first appear."""

    groups: list[str]
    replicates: dict[str, list[BioReplicate]]
    layout: str  # "wide" or "long"
    group_column: str = ""
    bio_column: str = ""
    tech_column: str = ""
    value_column: str = ""
    missing: bool = False

    def bio_ids(self, group: str) -> list[str]:
        return [item.bio_id for item in self.replicates[group]]

    def n_bio(self) -> dict[str, int]:
        return {group: len(self.replicates[group]) for group in self.groups}

    def n_tech(self) -> dict[str, int]:
        return {
            group: sum(len(item.values) for item in self.replicates[group])
            for group in self.groups
        }

    def tech_counts(self) -> list[int]:
        return [
            len(item.values)
            for group in self.groups
            for item in self.replicates[group]
        ]

    def unequal_tech(self) -> bool:
        counts = [count for count in self.tech_counts() if count > 0]
        if len(counts) < 2:
            return False
        return max(counts) >= UNEQUAL_RATIO * min(counts)

    def nested_suggested(self) -> bool:
        return self.missing or self.unequal_tech()

    def per_bio(self) -> list[dict[str, Any]]:
        rows = []
        for group in self.groups:
            for item in self.replicates[group]:
                rows.append({
                    "group": group,
                    "bio": item.bio_id,
                    "n_tech": len(item.values),
                    "mean": float(np.mean(item.values)),
                })
        return rows


def looks_like_long_superplot(
    rows: Sequence[Sequence[Any]], config: PrismConfig | None = None
) -> bool:
    """Whether the header row names Group / Bio / Value (or the chosen columns)."""
    if not rows or not rows[0]:
        return False
    headers = [_text(cell) for cell in rows[0]]
    config = config or PrismConfig()
    # An explicit column name that is not in the table is an error, not a
    # reason to fall through to the wide layout.
    group = _match_header(headers, GROUP_HEADERS, config.preset_group_column)
    bio = _match_header(headers, BIO_HEADERS, config.preset_bio_column)
    value = _match_header(headers, VALUE_HEADERS, config.preset_value_column)
    if config.preset_tech_column:
        _match_header(headers, TECH_HEADERS, config.preset_tech_column)
    return group is not None and bio is not None and value is not None


def looks_like_wide_superplot(rows: Sequence[Sequence[Any]]) -> bool:
    """Whether row 2 holds biological replicate IDs rather than measurements."""
    if len(rows) < 3 or not rows[0] or not rows[1]:
        return False
    filled_ids = [cell for cell in rows[1] if not _blank(cell)]
    if not filled_ids:
        return False
    later_filled = 0
    later_numeric = 0
    for row in rows[2:]:
        for cell in row:
            if _blank(cell):
                continue
            later_filled += 1
            if _number(cell) is not None:
                later_numeric += 1
    if later_filled == 0 or later_numeric != later_filled:
        return False
    # Non-numeric IDs (C1, D1) mark the official wide layout. Numeric IDs
    # (1, 2, 3) are accepted when the caller asked for SuperPlot; this helper
    # is only a guess for the migration option.
    return any(_number(cell) is None for cell in filled_ids)


def parse_table(
    rows: Sequence[Sequence[Any]], config: PrismConfig | None = None
) -> SuperplotTable:
    """Read a SuperPlot wide or long table. Does not rewrite *rows*."""
    config = config or PrismConfig()
    if not rows or not rows[0]:
        raise ValueError("The table needs a header row and data rows.")
    width = max(len(row) for row in rows)
    padded = [list(row) + [None] * (width - len(row)) for row in rows]
    explicit = any((
        config.preset_group_column,
        config.preset_bio_column,
        config.preset_tech_column,
        config.preset_value_column,
    ))
    if explicit or looks_like_long_superplot(padded, config):
        return _parse_long(padded, config)
    return _parse_wide(padded, config)


def _parse_long(rows: list[list[Any]], config: PrismConfig) -> SuperplotTable:
    headers = [_text(cell) for cell in rows[0]]
    group_i = _match_header(headers, GROUP_HEADERS, config.preset_group_column)
    bio_i = _match_header(headers, BIO_HEADERS, config.preset_bio_column)
    value_i = _match_header(headers, VALUE_HEADERS, config.preset_value_column)
    tech_i = _match_header(headers, TECH_HEADERS, config.preset_tech_column)
    if group_i is None or bio_i is None or value_i is None:
        raise ValueError(
            "A SuperPlot long table needs Group, Bio and Value columns "
            "(or 组, 生物学重复, 数值). Name them with preset_group_column, "
            "preset_bio_column and preset_value_column if the headers differ."
        )
    groups: list[str] = []
    replicates: dict[str, list[BioReplicate]] = {}
    index: dict[tuple[str, str], BioReplicate] = {}
    pending_blanks: list[tuple[str, str]] = []
    missing = False
    for number, row in enumerate(rows[1:], start=2):
        if all(_blank(cell) for cell in row):
            continue
        value = _number(row[value_i])
        group = _text(row[group_i])
        bio = _text(row[bio_i])
        if value is None:
            if not _blank(row[value_i]):
                raise ValueError(f"Row {number} has a Value that is not a number.")
            # A blank value does not create a group or replicate. Record it
            # only when that biological replicate already has a measurement,
            # or after the table is read if the measurement comes later.
            if group and bio:
                pending_blanks.append((group, bio))
            continue
        if not group or not bio:
            raise ValueError(
                f"Row {number} has a value but no "
                f"{'Group' if not group else _id_label(config)}. "
                "XSTARS does not guess which rows belong together."
            )
        if group not in replicates:
            groups.append(group)
            replicates[group] = []
        key = (group, bio)
        item = index.get(key)
        if item is None:
            item = BioReplicate(bio)
            index[key] = item
            replicates[group].append(item)
        item.values.append(value)
        if tech_i is not None:
            item.tech_ids.append(_text(row[tech_i]))
    for group, bio in pending_blanks:
        item = index.get((group, bio))
        if item is not None and item.values:
            item.n_blank += 1
            missing = True
    table = SuperplotTable(
        groups=groups,
        replicates=replicates,
        layout="long",
        group_column=headers[group_i],
        bio_column=headers[bio_i],
        tech_column=headers[tech_i] if tech_i is not None else "",
        value_column=headers[value_i],
        missing=missing,
    )
    _validate(table, config)
    return table


def _parse_wide(rows: list[list[Any]], config: PrismConfig | None = None) -> SuperplotTable:
    if len(rows) < 3:
        singular, _ = _unit_words(config)
        kind = "sample" if _sample_units(config) else "SuperPlot wide"
        measurement = "field counts" if _sample_units(config) else "technical measurements"
        raise ValueError(
            f"A {kind} table needs a group row, a {singular} "
            f"row, and at least one row of {measurement}."
        )
    raw_groups = [_text(cell) for cell in rows[0]]
    groups_filled: list[str] = []
    last = ""
    for name in raw_groups:
        if name:
            last = name
        groups_filled.append(last)
    if not any(groups_filled):
        raise ValueError("The first row of a SuperPlot wide table holds the group names.")
    bio_ids = [_text(cell) for cell in rows[1]]
    groups: list[str] = []
    replicates: dict[str, list[BioReplicate]] = {}
    columns: list[tuple[str, BioReplicate]] = []
    missing = False
    tech_rows = [
        row for row in rows[2:]
        if not all(_blank(cell) for cell in row)
    ]
    for column, (group, bio) in enumerate(zip(groups_filled, bio_ids)):
        if not group and not bio:
            continue
        if not group:
            raise ValueError(
                f"Column {column + 1} has a {_id_label(config)} but no group."
            )
        if not bio:
            # Empty trailing columns are ignored; a named group needs an ID.
            if any(not _blank(row[column]) for row in rows[2:]):
                raise ValueError(
                    f"Column {column + 1} ({group}) has measurements but no "
                    f"{_id_label(config)}. XSTARS does not guess which "
                    "columns belong together."
                )
            continue
        if group not in replicates:
            groups.append(group)
            replicates[group] = []
        if any(item.bio_id == bio for item in replicates[group]):
            singular, _ = _unit_words(config)
            raise ValueError(
                f"{singular.capitalize()} {bio!r} appears twice in group {group!r}."
            )
        item = BioReplicate(bio)
        replicates[group].append(item)
        columns.append((group, item))
        blanks = 0
        for row in tech_rows:
            cell = row[column] if column < len(row) else None
            if _blank(cell):
                blanks += 1
                continue
            value = _number(cell)
            if value is None:
                singular, _ = _unit_words(config)
                measurement = (
                    "Field counts" if _sample_units(config) else "Technical measurements"
                )
                raise ValueError(
                    f"{measurement} must be numbers; got {cell!r} "
                    f"in group {group}, {singular} {bio}."
                )
            item.values.append(value)
        # A blank counts only inside a replicate that otherwise has measurements.
        if item.values and blanks:
            item.n_blank = blanks
            missing = True
    table = SuperplotTable(
        groups=groups,
        replicates=replicates,
        layout="wide",
        group_column="Group",
        bio_column="Bio",
        tech_column="",
        value_column="Value",
        missing=missing,
    )
    _validate(table, config)
    return table


def _validate(table: SuperplotTable, config: PrismConfig | None = None) -> None:
    if len(table.groups) < 2:
        raise ValueError("Need at least 2 groups for comparison.")
    empty = [
        f"{group}/{item.bio_id}"
        for group in table.groups
        for item in table.replicates[group]
        if not item.values
    ]
    if empty:
        # A biological replicate with no valid measurement is absent, not zero.
        for group in table.groups:
            table.replicates[group] = [
                item for item in table.replicates[group] if item.values
            ]
    small = [group for group in table.groups if len(table.replicates[group]) < 3]
    if small:
        _, plural = _unit_words(config)
        raise ValueError(
            f"Each group needs at least 3 {plural}: "
            + ", ".join(small) + "."
        )


def keep_shared_bio(
    table: SuperplotTable, config: PrismConfig | None = None
) -> SuperplotTable:
    """Drop biological replicates that are missing from any group (paired)."""
    shared = set(table.bio_ids(table.groups[0]))
    for group in table.groups[1:]:
        shared &= set(table.bio_ids(group))
    if len(shared) < 3:
        singular, _ = _unit_words(config)
        label = "Paired sample averaging" if _sample_units(config) else "Paired SuperPlot"
        raise ValueError(
            f"{label} needs at least 3 {singular} IDs "
            "present in every group."
        )
    replicates = {
        group: [item for item in table.replicates[group] if item.bio_id in shared]
        for group in table.groups
    }
    kept = SuperplotTable(
        groups=list(table.groups),
        replicates=replicates,
        layout=table.layout,
        group_column=table.group_column,
        bio_column=table.bio_column,
        tech_column=table.tech_column,
        value_column=table.value_column,
        missing=False,
    )
    # Missing means a blank measurement on a kept paired replicate, not
    # unequal filled counts and not a blank on an excluded ID.
    kept.missing = any(
        item.n_blank
        for group in kept.groups
        for item in kept.replicates[group]
    )
    return kept


def table_from_dict(value: Any) -> SuperplotTable | None:
    """Rebuild a nested table from an artifact snapshot."""
    if value is None:
        return None
    if isinstance(value, SuperplotTable):
        return value
    if not isinstance(value, dict):
        raise ValueError("SuperPlot rebuild data is not a nested table.")
    replicates: dict[str, list[BioReplicate]] = {}
    raw = value.get("replicates") or {}
    for group, items in raw.items():
        replicates[str(group)] = [
            item if isinstance(item, BioReplicate) else BioReplicate(
                bio_id=str(item["bio_id"]),
                values=[float(v) for v in item.get("values", [])],
                tech_ids=[str(v) for v in item.get("tech_ids", [])],
                n_blank=int(item.get("n_blank", 0)),
            )
            for item in items
        ]
    return SuperplotTable(
        groups=[str(group) for group in value.get("groups", list(replicates))],
        replicates=replicates,
        layout=str(value.get("layout") or "wide"),
        group_column=str(value.get("group_column") or ""),
        bio_column=str(value.get("bio_column") or ""),
        tech_column=str(value.get("tech_column") or ""),
        value_column=str(value.get("value_column") or ""),
        missing=bool(value.get("missing", False)),
    )


def aggregate_means(
    table: SuperplotTable,
    how: TechAggregate = TechAggregate.MEAN,
    *,
    paired: bool = False,
    config: PrismConfig | None = None,
) -> pd.DataFrame:
    """Biological-replicate means as a wide table (columns = groups).

    Unpaired: each group stacks its biological replicates. Paired: rows are
    biological replicate IDs that appear in every group; a missing partner
    drops that ID, matching the existing paired rule.
    """
    if paired:
        shared = set(table.bio_ids(table.groups[0]))
        for group in table.groups[1:]:
            shared &= set(table.bio_ids(group))
        if len(shared) < 3:
            singular, _ = _unit_words(config)
            label = "Paired sample averaging" if _sample_units(config) else "Paired SuperPlot"
            raise ValueError(
                f"{label} needs at least 3 {singular} IDs "
                "present in every group."
            )
        order = [bio for bio in table.bio_ids(table.groups[0]) if bio in shared]
        data = {}
        lookup = {
            group: {item.bio_id: item for item in table.replicates[group]}
            for group in table.groups
        }
        for group in table.groups:
            data[group] = [lookup[group][bio].aggregate(how) for bio in order]
        frame = pd.DataFrame(data)
        frame.index = order
        return frame
    columns: dict[str, list[float]] = {}
    height = max(len(table.replicates[group]) for group in table.groups)
    for group in table.groups:
        values = [item.aggregate(how) for item in table.replicates[group]]
        columns[group] = values + [float("nan")] * (height - len(values))
    return pd.DataFrame(columns)


def nested_caution(table: SuperplotTable, config: PrismConfig) -> str:
    """Hint to offer Nested; empty when Nested is already chosen or not needed."""
    if config.preset_superplot_test is SuperplotTest.NESTED:
        return ""
    if table.nested_suggested():
        return NESTED_HINT
    return ""


def nested_hint(
    *,
    suggested: bool,
    nested_chosen: bool,
) -> str:
    """One line for the settings window, same role as the ordinal hint."""
    if suggested and not nested_chosen:
        return NESTED_HINT
    return ""


def analyze_table(
    table: SuperplotTable, config: PrismConfig
) -> tuple[pd.DataFrame, StatsResult]:
    """Aggregate, then run the chosen test. Nested never turns itself on."""
    how = config.preset_tech_aggregate
    if config.paired:
        table = keep_shared_bio(table, config)
    means = aggregate_means(table, how, paired=config.paired, config=config)
    if config.preset_superplot_test is SuperplotTest.NESTED:
        if config.paired:
            _, plural = _unit_words(config)
            measurement = "fields" if _sample_units(config) else "technical replicates"
            raise ValueError(
                f"The nested model is for independent {plural}. "
                f"For a paired design, keep the default test: average {measurement}, "
                "then the paired tests."
            )
        result = nested_stats(table, config)
    else:
        result = StatsEngine(config).analyze(means)
    caution = nested_caution(table, config)
    if caution and caution not in result.cautions:
        result.cautions.append(caution)
        result.summary.append(["Note", caution])
    _, plural = _unit_words(config)
    averaged = "fields" if _sample_units(config) else "technical measurements"
    n_note = (
        f"n is the number of {plural}"
        + (
            f" ({averaged} averaged by {how.value})"
            if config.preset_superplot_test is SuperplotTest.MEANS
            else " (nested model)"
        )
        + "."
    )
    result.summary.append(["n unit", n_note])
    for group in table.groups:
        result.summary.append([
            f"{group} n_bio / n_tech",
            f"{table.n_bio()[group]} / {table.n_tech()[group]}",
        ])
    return means, result


def nested_stats(table: SuperplotTable, config: PrismConfig) -> StatsResult:
    """Nested t-test or nested one-way ANOVA on the technical measurements.

    Biological replicates are nested in groups. The error term for groups is
    the variation among biological replicates. This is not the same P value
    as a t-test on the averages when technical *n* is unequal.
    """
    names = list(table.groups)
    k = len(names)
    # Nested ANOVA uses every technical measurement.
    ss_tech = 0.0
    df_tech = 0
    bio_means: list[list[tuple[float, int]]] = []  # (mean, n_tech) per group
    all_values: list[float] = []
    for group in names:
        items = []
        for item in table.replicates[group]:
            values = np.asarray(item.values, dtype=float)
            mean = float(values.mean())
            items.append((mean, int(values.size)))
            ss_tech += float(((values - mean) ** 2).sum())
            df_tech += int(values.size) - 1
            all_values.extend(values.tolist())
        bio_means.append(items)
    n_bio = [len(items) for items in bio_means]
    n_obs = [sum(n for _, n in items) for items in bio_means]
    grand = float(np.mean(all_values))
    group_means = [
        float(np.average([mean for mean, _ in items], weights=[n for _, n in items]))
        for items in bio_means
    ]
    ss_group = sum(n * (mean - grand) ** 2 for n, mean in zip(n_obs, group_means))
    df_group = k - 1
    ss_bio = 0.0
    for items, gmean in zip(bio_means, group_means):
        for mean, n in items:
            ss_bio += n * (mean - gmean) ** 2
    df_bio = sum(n_bio) - k
    if df_bio < 1 or df_group < 1:
        _, plural = _unit_words(config)
        raise ValueError(f"A nested model needs at least 3 {plural} in each group.")
    ms_group = ss_group / df_group
    ms_bio = ss_bio / df_bio if df_bio else float("nan")
    if not np.isfinite(ms_bio) or ms_bio <= 0:
        _, plural = _unit_words(config)
        raise ValueError(f"The nested model needs variation among {plural}.")
    f_stat = ms_group / ms_bio
    p_omni = float(stats.f.sf(f_stat, df_group, df_bio))

    control = None
    if k > 2 and config.comparisons is not ComparisonMode.ALL_PAIRS:
        from .stats_engine import resolve_control
        control = resolve_control(config, names)

    result = StatsResult(
        decision_path="",
        normality_test="Shapiro-Wilk",
        control_group=control if k > 2 else None,
        selection="User",
        auto_method="",
    )
    # Descriptive normality on biological-replicate means (the experimental unit).
    means_frame = aggregate_means(table, config.preset_tech_aggregate, paired=False)
    for group in names:
        values = means_frame[group].dropna().to_numpy(dtype=float)
        if len(values) >= 3:
            result.normality_pvalues[group] = float(stats.shapiro(values).pvalue)
        else:
            result.normality_pvalues[group] = float("nan")

    if k == 2:
        t_stat = math.copysign(math.sqrt(f_stat), group_means[0] - group_means[1])
        p_value = p_omni  # two-sided nested t equals the nested ANOVA F
        result.method = "Nested t-test"
        result.pairs = [PairResult(
            names[0], names[1], "Nested t-test", float(t_stat), float(p_value),
            _stars(float(p_value), config.alpha),
        )]
        result.decision_path = "User: 2 groups, nested → Nested t-test"
        result.omnibus_test = None
    else:
        result.omnibus_test = "Nested ANOVA"
        result.omnibus_statistic = float(f_stat)
        result.omnibus_p = p_omni
        result.omnibus_df = (float(df_group), float(df_bio))
        posthoc = _nested_posthoc_choice(config, control is not None)
        pairs = _nested_posthoc(
            names, group_means, n_obs, ms_bio, df_bio, control, config, posthoc,
        )
        result.pairs = pairs
        label = POSTHOC_LABELS[posthoc]
        result.method = f"Nested ANOVA + {label}"
        target = f" vs {control}" if control else ""
        result.decision_path = f"User: {k} groups, nested → Nested ANOVA → {label}{target}"

    if config.annotation_format is AnnotationFormat.LETTERS:
        ranking = {name: -mean for name, mean in zip(names, group_means)}
        letters = compact_letters(means_order(ranking), (
            (pair.group_a, pair.group_b) for pair in result.pairs
            if np.isfinite(pair.p_value) and pair.p_value < config.alpha
        ))
        result.letters = {name: letters[name] for name in names}

    notes: list[str] = []
    result.summary = _nested_summary(result, k, notes)
    return result


def _nested_posthoc_choice(config: PrismConfig, vs_control: bool) -> PostHoc:
    choices = posthoc_choices(StatsMethod.EQUAL_VARIANCE, False, vs_control)
    if config.posthoc is PostHoc.AUTO:
        return choices[0]
    if config.posthoc not in choices:
        allowed = ", ".join(POSTHOC_LABELS[item] for item in choices)
        raise ValueError(
            f"{POSTHOC_LABELS.get(config.posthoc, config.posthoc.value)} does not fit "
            f"nested ANOVA; choose {allowed}."
        )
    return config.posthoc


def _nested_posthoc(
    names: list[str],
    means: list[float],
    n_obs: list[int],
    ms_bio: float,
    df_bio: int,
    control: str | None,
    config: PrismConfig,
    posthoc: PostHoc,
) -> list[PairResult]:
    """Pairwise tests on nested group means.

    ``ms_bio`` is on the technical-measurement scale, so the standard error
    uses the number of technical measurements in each group, not the number
    of biological replicates.
    """
    index = {name: i for i, name in enumerate(names)}
    if control:
        others = [name for name in names if name != control]
        idx = [(index[control], index[name]) for name in others]
    else:
        idx = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]
    ts = []
    raw_p = []
    for i, j in idx:
        se = math.sqrt(ms_bio * (1 / n_obs[i] + 1 / n_obs[j]))
        t_stat = (means[i] - means[j]) / se if se else float("nan")
        ts.append(t_stat)
        raw_p.append(
            float(2 * stats.t.sf(abs(t_stat), df_bio)) if np.isfinite(t_stat) else float("nan")
        )
    if posthoc is PostHoc.TUKEY:
        k = len(names)
        ps = []
        stats_out = []
        for t_stat in ts:
            q = abs(t_stat) * math.sqrt(2.0) if np.isfinite(t_stat) else float("nan")
            stats_out.append(q)
            ps.append(
                float(stats.studentized_range.sf(q, k, df_bio)) if np.isfinite(q) else float("nan")
            )
        label = "Tukey (nested)"
        ts = stats_out
    elif posthoc is PostHoc.DUNNETT:
        assert control is not None
        c = index[control]
        weights = [math.sqrt(n_obs[j] / (n_obs[j] + n_obs[c])) for _, j in idx]
        ps = [
            _dunnett_p(t, weights, df_bio) if np.isfinite(t) else float("nan")
            for t in ts
        ]
        label = "Dunnett (nested)"
    else:
        ps = _adjust(raw_p, posthoc)
        label = f"Nested t-test ({POSTHOC_LABELS[posthoc]})"
    pairs = []
    for (i, j), t_stat, p_value in zip(idx, ts, ps):
        a, b = (control, names[j]) if control else (names[i], names[j])
        pairs.append(PairResult(
            a, b, label, float(t_stat), float(p_value),
            _stars(float(p_value), config.alpha),
        ))
    return pairs


def _nested_summary(result: StatsResult, k: int, notes: list[str]) -> list[list[str]]:
    rows = [["Test", result.method], ["Chosen by", "User (nested model)"]]
    if k > 2:
        rows.append([
            "Comparisons",
            "All pairwise" if result.control_group is None
            else f"Each group vs {result.control_group}",
        ])
    if result.omnibus_test is not None:
        df = result.omnibus_df or (float("nan"), float("nan"))
        rows.append([
            result.omnibus_test,
            f"F({df[0]:.0f}, {df[1]:.0f}) = {result.omnibus_statistic:.4g}, P = {result.omnibus_p:.4g}",
        ])
    rows.append([
        f"Normality ({result.normality_test})",
        "; ".join(
            f"{name} {p:.4g}" if np.isfinite(p) else f"{name} not tested"
            for name, p in result.normality_pvalues.items()
        ),
    ])
    if result.letters:
        rows.append(["Letters", "; ".join(f"{g} {s}" for g, s in result.letters.items())])
    rows.extend(["Note", note] for note in notes)
    return rows


def provenance_fields(table: SuperplotTable, config: PrismConfig) -> dict[str, Any]:
    """New provenance keys only; existing keys stay as they are."""
    info: dict[str, Any] = {
        "n_unit": "biological",
        "tech_aggregate": config.preset_tech_aggregate.value,
        "superplot_test": config.preset_superplot_test.value,
        "table_layout": table.layout,
    }
    if table.group_column:
        info["group_column"] = table.group_column
    if table.bio_column:
        info["bio_column"] = table.bio_column
    if table.tech_column:
        info["tech_column"] = table.tech_column
    if table.value_column:
        info["value_column"] = table.value_column
    if config.paired:
        info["paired_by"] = "bio"
    return info


def attach_plot_data(frame: pd.DataFrame, table: SuperplotTable) -> pd.DataFrame:
    """Keep the nested table on the means frame the figure is drawn from."""
    frame = frame.copy()
    frame.attrs["superplot"] = table
    return frame


LONG_CONVERT_PROMPT = (
    "This selection looks like a long table. Convert it to a SuperPlot "
    "wide table with Transform Data? The original table stays unchanged "
    "unless you confirm."
)


def looks_like_superplot_selection(
    rows: Sequence[Sequence[Any]], config: PrismConfig | None = None
) -> bool:
    """Whether a selection is a SuperPlot long table or a wide table with IDs."""
    return looks_like_long_superplot(rows, config) or looks_like_wide_superplot(rows)


def dialog_preview(
    rows: Sequence[Sequence[Any]], config: PrismConfig | None = None
) -> tuple[list[str], dict[str, int], bool, str, bool]:
    """Groups, sizes, Nested hint, layout, and whether parse succeeded.

    A SuperPlot dialog still opens when the headers are not recognised, so
    the user can map Group, Bio, Tech and Value. Provisional groups are the
    header names until that mapping succeeds.
    """
    names = [_text(cell) for cell in (rows[0] if rows else [])]
    try:
        table = parse_table(rows, config)
    except ValueError:
        filled = [name for name in names if name]
        groups = list(dict.fromkeys(filled)) or ["Group"]
        repeated = len(groups) < len(filled)
        # Repeated group names are the official wide layout. Only unique
        # headers of three or more columns are treated as an unmapped long table.
        layout = "long" if (not repeated and len(filled) >= 3) else "wide"
        return groups, {group: 0 for group in groups}, False, layout, False
    return (
        list(table.groups),
        table.n_bio(),
        table.nested_suggested(),
        table.layout,
        True,
    )


def convert_long_table(
    rows: Sequence[Sequence[Any]], config: PrismConfig | None = None
) -> list[list[Any]]:
    """Long SuperPlot table → wide group / bio / technical rows. Does not write."""
    from .tools.reshape import LongLayout, guess_long_layout, long_to_wide

    config = config or PrismConfig()
    if not rows or not rows[0]:
        raise ValueError("The table needs a header row and data rows.")
    headers = [_text(cell) for cell in rows[0]]
    group = _match_header(headers, GROUP_HEADERS, config.preset_group_column)
    bio = _match_header(headers, BIO_HEADERS, config.preset_bio_column)
    value = _match_header(headers, VALUE_HEADERS, config.preset_value_column)
    tech = _match_header(headers, TECH_HEADERS, config.preset_tech_column)
    if group is None or bio is None or value is None:
        layout = guess_long_layout(rows)
        if layout.bio is None:
            raise ValueError(
                "A SuperPlot long table needs Group, Bio and Value columns "
                "(or 组, 生物学重复, 数值)."
            )
    else:
        layout = LongLayout(groups=group, values=value, bio=bio, tech=tech)
    return long_to_wide(rows, layout)
