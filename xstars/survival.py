"""Kaplan–Meier survival analysis: tables, curves, tests, medians, hazard ratios.

Reads a long table (Time / Event / Group) or a Prism survival wide table,
fits a Kaplan–Meier curve per group, and compares the curves. The default
test is the log-rank test (Mantel–Haenszel, weight 1). Gehan–Breslow–Wilcoxon
runs only when it is chosen. Three or more groups get an overall test; after
a significant overall result the pairs are compared, Holm by default.

Median survival uses the staircase curve. A curve that is horizontal at 50%
takes the average of the two ends of that plateau (Machin). The 95% CI of
the median is Brookmeyer–Crowley on the complementary log-log scale, the
method Prism 11.2 reports. Two groups also get the log-rank (O/E) and
Mantel–Haenszel hazard ratios.

Multivariable Cox regression, stratified tests, time-dependent covariates,
competing risks and mean survival are not supported.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats

from .config import PrismConfig
from .fingerprint import table_rows
from .look import look_for
from .provenance import attach
from .stats_engine import PairResult, _stars

__all__ = [
    "COX_UNSUPPORTED",
    "HAZARD_RATIO_LIMITS",
    "SurvivalResult",
    "analyze_survival",
    "kaplan_meier",
    "read_survival_table",
]

COX_UNSUPPORTED = (
    "XSTARS does not support multivariable Cox regression, stratified log-rank, "
    "time-dependent covariates, competing risks, or mean survival."
)

HAZARD_RATIO_LIMITS = (
    "A hazard ratio assumes proportional hazards. If the curves cross, a single "
    "hazard ratio is not meaningful. The hazard ratio is not the ratio of median "
    "survival times. With tied event times, or a hazard ratio far from 1, the "
    "log-rank and Mantel–Haenszel estimates can differ."
)

_TIME_NAMES = frozenset({"time", "days", "day", "t", "x", "elapsed", "survival time"})
_EVENT_NAMES = frozenset({"event", "status", "censor", "censored", "outcome"})
_GROUP_NAMES = frozenset({"group", "treatment", "arm", "cohort"})
_Z95 = float(stats.norm.ppf(0.975))
_MIN_PER_GROUP = 3
_MIN_GROUPS = 2


# ------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------


@dataclass(frozen=True)
class SurvivalRow:
    """One subject: elapsed time, event flag, group, and the source row (1-based, with header)."""

    time: float
    event: int
    group: str
    row: int
    subject: str = ""


@dataclass
class SurvivalTable:
    """Subjects after reading, plus how the table was recognised."""

    rows: list[SurvivalRow]
    groups: list[str]
    layout: str  # "long" or "prism"
    event_code: int
    censor_code: int
    time_unit: str = ""

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Time": [row.time for row in self.rows],
                "Event": [row.event for row in self.rows],
                "Group": [row.group for row in self.rows],
            }
        )


def _norm_name(value: Any) -> str:
    return str(value or "").strip().lower()


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "<na>"}


def _as_rows(table: Any) -> list[list[Any]]:
    rows = table_rows(table)
    if not rows or not rows[0]:
        raise ValueError("The table needs a header row and data rows.")
    width = max(len(row) for row in rows)
    return [list(row) + [None] * (width - len(row)) for row in rows]


def _parse_time(value: Any, row: int, subject: str) -> float:
    where = f"row {row}" + (f" ({subject})" if subject else "")
    if _is_blank(value):
        raise ValueError(f"Survival time is empty in {where}.")
    try:
        time = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Survival time is not a number in {where}: {value!r}.") from None
    if not math.isfinite(time):
        raise ValueError(f"Survival time is not a finite number in {where}.")
    if time < 0:
        raise ValueError(f"Survival time is negative in {where}: {time}.")
    if time == 0:
        raise ValueError(
            f"Survival time is 0 in {where}. XSTARS refuses time 0 rather than dropping the row."
        )
    return time


def _parse_event(value: Any, row: int, subject: str, event_code: int, censor_code: int) -> int:
    where = f"row {row}" + (f" ({subject})" if subject else "")
    if _is_blank(value):
        raise ValueError(f"Event code is empty in {where}.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Event code is not an allowed integer in {where}: {value!r}.") from None
    if not math.isfinite(number) or number != int(number):
        raise ValueError(f"Event code is not an allowed integer in {where}: {value!r}.")
    code = int(number)
    if code == event_code:
        return 1
    if code == censor_code:
        return 0
    raise ValueError(
        f"Event code {code} in {where} is not the event code {event_code} "
        f"or the censor code {censor_code}."
    )


def _header_index(header: Sequence[Any], names: frozenset[str]) -> int | None:
    for index, cell in enumerate(header):
        if _norm_name(cell) in names:
            return index
    return None


def _looks_like_prism(rows: list[list[Any]], event_code: int, censor_code: int) -> bool:
    """Wide survival table: first column time, later columns groups with codes or empty.

    A row that fills two group columns still looks like a Prism table; reading
    then refuses it and names the row.
    """
    if len(rows[0]) < 3:
        return False
    allowed = {event_code, censor_code}
    saw_code = False
    for row in rows[1:]:
        for cell in row[1:]:
            if _is_blank(cell):
                continue
            try:
                number = float(cell)
            except (TypeError, ValueError):
                return False
            if number != int(number) or int(number) not in allowed:
                return False
            saw_code = True
    return saw_code


def read_survival_table(
    table: Any,
    *,
    event_code: int = 1,
    censor_code: int = 0,
    time_unit: str = "",
) -> SurvivalTable:
    """Read a long Time/Event/Group table or a Prism survival wide table.

    Long tables are the MCP format. Other integer event codes must be given;
    they are not guessed. Time 0 is refused.
    """
    if event_code == censor_code:
        raise ValueError("The event code and the censor code must be different.")
    rows = _as_rows(table)
    header = rows[0]
    time_i = _header_index(header, _TIME_NAMES)
    event_i = _header_index(header, _EVENT_NAMES)
    group_i = _header_index(header, _GROUP_NAMES)
    if time_i is not None and event_i is not None and group_i is not None:
        return _read_long(rows, time_i, event_i, group_i, event_code, censor_code, time_unit)
    if _looks_like_prism(rows, event_code, censor_code):
        return _read_prism(rows, event_code, censor_code, time_unit)
    raise ValueError(
        "A survival table is a long table with Time, Event and Group columns, "
        "or a Prism survival table with elapsed time in the first column and "
        "one group column per treatment (1 = event, 0 = censored by default)."
    )


def _read_long(
    rows: list[list[Any]],
    time_i: int,
    event_i: int,
    group_i: int,
    event_code: int,
    censor_code: int,
    time_unit: str,
) -> SurvivalTable:
    parsed: list[SurvivalRow] = []
    groups: list[str] = []
    for offset, row in enumerate(rows[1:], start=2):
        if all(_is_blank(cell) for cell in row):
            continue
        group = str(row[group_i]).strip() if not _is_blank(row[group_i]) else ""
        if not group:
            raise ValueError(f"Group is empty in row {offset}.")
        time = _parse_time(row[time_i], offset, group)
        event = _parse_event(row[event_i], offset, group, event_code, censor_code)
        parsed.append(SurvivalRow(time, event, group, offset, group))
        if group not in groups:
            groups.append(group)
    return _checked_table(parsed, groups, "long", event_code, censor_code, time_unit)


def _read_prism(
    rows: list[list[Any]],
    event_code: int,
    censor_code: int,
    time_unit: str,
) -> SurvivalTable:
    header = rows[0]
    groups = [str(cell).strip() for cell in header[1:]]
    if any(not name for name in groups):
        raise ValueError("Every Prism survival group column needs a name.")
    if len(set(groups)) != len(groups):
        raise ValueError("Prism survival group column names must be unique.")
    parsed: list[SurvivalRow] = []
    for offset, row in enumerate(rows[1:], start=2):
        if all(_is_blank(cell) for cell in row):
            continue
        filled = [
            (groups[i], row[i + 1])
            for i in range(len(groups))
            if not _is_blank(row[i + 1])
        ]
        if len(filled) > 1:
            names = ", ".join(name for name, _ in filled)
            raise ValueError(
                f"row {offset} fills more than one group column ({names}). "
                "A Prism survival row belongs to one group."
            )
        if not filled:
            raise ValueError(f"row {offset} has a time but no group event code.")
        group, code = filled[0]
        time = _parse_time(row[0], offset, group)
        event = _parse_event(code, offset, group, event_code, censor_code)
        parsed.append(SurvivalRow(time, event, group, offset, group))
    return _checked_table(parsed, groups, "prism", event_code, censor_code, time_unit)


def _checked_table(
    rows: list[SurvivalRow],
    groups: list[str],
    layout: str,
    event_code: int,
    censor_code: int,
    time_unit: str,
) -> SurvivalTable:
    if len(groups) < _MIN_GROUPS:
        raise ValueError(f"Survival analysis needs at least {_MIN_GROUPS} groups.")
    if not rows:
        raise ValueError("The survival table has no subjects.")
    counts = {name: 0 for name in groups}
    events = 0
    for row in rows:
        counts[row.group] = counts.get(row.group, 0) + 1
        events += row.event
    for name in groups:
        n = counts.get(name, 0)
        if n < _MIN_PER_GROUP:
            raise ValueError(
                f"Group '{name}' has only {n} valid subjects (minimum {_MIN_PER_GROUP})."
            )
    if events < 1:
        raise ValueError("Survival analysis needs at least one event in the table.")
    return SurvivalTable(rows, groups, layout, event_code, censor_code, time_unit)


# ------------------------------------------------------------------
# Kaplan–Meier
# ------------------------------------------------------------------


@dataclass
class KMCurve:
    """One group's Kaplan–Meier curve and median."""

    group: str
    n: int
    events: int
    censored: int
    times: np.ndarray  # unique event/censor times, ascending
    survival: np.ndarray
    n_risk: np.ndarray
    n_event: np.ndarray
    n_censor: np.ndarray
    greenwood: np.ndarray  # variance of S(t)
    lower: np.ndarray  # complementary log-log 95% CI of S(t)
    upper: np.ndarray
    censor_times: np.ndarray
    median: float | None
    median_low: float | None
    median_high: float | None
    notes: list[str] = field(default_factory=list)

    def survival_at(self, time: float) -> float:
        if time < 0 or len(self.times) == 0:
            return 1.0
        index = int(np.searchsorted(self.times, time, side="right") - 1)
        if index < 0:
            return 1.0
        return float(self.survival[index])

    def at_risk_at(self, time: float) -> int:
        """Subjects still in follow-up at *time* (event or censoring at *time* still count)."""
        return int(np.sum((self._times >= time) & np.isfinite(self._times)))

    _times: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)


def _loglog_ci(survival: float, variance: float, z: float = _Z95) -> tuple[float, float]:
    """Complementary log-log CI of one Kaplan–Meier survival probability."""
    if not math.isfinite(survival) or survival <= 0.0:
        return (float("nan"), float("nan"))
    if survival >= 1.0 or variance <= 0.0:
        return (1.0, 1.0) if survival >= 1.0 else (survival, survival)
    log_s = math.log(survival)
    se = math.sqrt(variance) / abs(survival * log_s)
    g = math.log(-log_s)
    upper = math.exp(-math.exp(g - z * se))
    lower = math.exp(-math.exp(g + z * se))
    return (min(max(lower, 0.0), 1.0), min(max(upper, 0.0), 1.0))


def kaplan_meier(times: Sequence[float], events: Sequence[int], group: str = "") -> KMCurve:
    """Kaplan–Meier curve, Greenwood variance, log-log CI, and median with CI."""
    time = np.asarray(times, dtype=float)
    event = np.asarray(events, dtype=int)
    if time.size == 0:
        raise ValueError(f"Group '{group}' has no subjects.")
    order = np.argsort(time, kind="stable")
    time, event = time[order], event[order]
    unique = np.unique(time)
    n = int(time.size)
    surv = 1.0
    greenwood_sum = 0.0
    records: list[tuple[float, float, int, int, int, float, float, float]] = []
    censor_times: list[float] = []
    remaining = n
    for t in unique:
        at_t = time == t
        d = int(event[at_t].sum())
        c = int(at_t.sum() - d)
        n_risk = remaining
        if d:
            if n_risk <= 0:
                raise ValueError(f"Group '{group}' has an event with nobody at risk.")
            surv *= 1.0 - d / n_risk
            if n_risk > d:
                greenwood_sum += d / (n_risk * (n_risk - d))
            elif surv > 0:
                greenwood_sum = float("inf")
        if c:
            censor_times.extend([float(t)] * c)
        variance = (surv ** 2) * greenwood_sum if math.isfinite(greenwood_sum) else float("inf")
        low, high = _loglog_ci(surv, variance if math.isfinite(variance) else 0.0)
        if surv <= 0.0:
            low, high = float("nan"), float("nan")
        records.append((float(t), surv, n_risk, d, c, variance, low, high))
        remaining -= d + c

    times_u = np.array([r[0] for r in records], dtype=float)
    survival = np.array([r[1] for r in records], dtype=float)
    n_risk = np.array([r[2] for r in records], dtype=int)
    n_event = np.array([r[3] for r in records], dtype=int)
    n_censor = np.array([r[4] for r in records], dtype=int)
    greenwood = np.array([r[5] for r in records], dtype=float)
    lower = np.array([r[6] for r in records], dtype=float)
    upper = np.array([r[7] for r in records], dtype=float)
    curve = KMCurve(
        group=group,
        n=n,
        events=int(event.sum()),
        censored=int(n - event.sum()),
        times=times_u,
        survival=survival,
        n_risk=n_risk,
        n_event=n_event,
        n_censor=n_censor,
        greenwood=greenwood,
        lower=lower,
        upper=upper,
        censor_times=np.array(censor_times, dtype=float),
        median=None,
        median_low=None,
        median_high=None,
    )
    curve._times = time
    curve.median = _median_survival(curve)
    curve.median_low, curve.median_high = _median_ci(curve)
    if curve.events == 0:
        curve.notes.append(
            f"Group '{group}' has 0 events; the median survival is usually undefined."
        )
    elif curve.median is None:
        curve.notes.append(
            f"Group '{group}' median survival is undefined: the curve stays above 50%."
        )
    return curve


def _median_survival(curve: KMCurve) -> float | None:
    """Staircase median; a plateau at 50% uses the Machin average of its ends."""
    if curve.survival.size == 0 or float(np.min(curve.survival)) > 0.5:
        return None
    hit = None
    for t, s in zip(curve.times, curve.survival):
        if float(s) <= 0.5:
            hit = (float(t), float(s))
            break
    if hit is None:
        return None
    t_hit, s_hit = hit
    if s_hit < 0.5:
        return t_hit
    next_drop = None
    last_on_plateau = t_hit
    for t, s in zip(curve.times, curve.survival):
        if float(t) < t_hit:
            continue
        if float(s) < 0.5:
            next_drop = float(t)
            break
        last_on_plateau = float(t)
    end = next_drop if next_drop is not None else last_on_plateau
    return 0.5 * (t_hit + end)


def _first_time_at_or_below(times: np.ndarray, values: np.ndarray, level: float) -> float | None:
    for t, value in zip(times, values):
        if math.isfinite(float(value)) and float(value) <= level:
            return float(t)
    return None


def _median_ci(curve: KMCurve) -> tuple[float | None, float | None]:
    """Brookmeyer–Crowley CI from the complementary log-log limits of S(t)."""
    # Brookmeyer–Crowley: the times at which the CI of S(t) covers 0.5.
    # Lower bound: first time the lower limit of S(t) is <= 0.5.
    # Upper bound: first time the upper limit of S(t) is <= 0.5.
    # One end can be undefined when that limit never reaches 0.5.
    low = _first_time_at_or_below(curve.times, curve.lower, 0.5)
    high = _first_time_at_or_below(curve.times, curve.upper, 0.5)
    return low, high


# ------------------------------------------------------------------
# Tests and hazard ratios
# ------------------------------------------------------------------


def _event_tables(
    table: SurvivalTable, groups: Sequence[str]
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Distinct times, and per group the times, events, and at-risk counts."""
    by_group = {name: [row for row in table.rows if row.group == name] for name in groups}
    all_times = np.array(sorted({row.time for row in table.rows}), dtype=float)
    times_g, events_g, risk_g = [], [], []
    for name in groups:
        t = np.array([row.time for row in by_group[name]], dtype=float)
        e = np.array([row.event for row in by_group[name]], dtype=int)
        times_g.append(t)
        events_g.append(e)
        risk_g.append(np.array([np.sum(t >= instant) for instant in all_times], dtype=float))
    return all_times, times_g, events_g, risk_g


def _weighted_logrank(
    table: SurvivalTable,
    groups: Sequence[str],
    *,
    weight: str,
) -> tuple[float, float, int, np.ndarray, np.ndarray]:
    """k-sample weighted log-rank. weight is 'logrank' (1) or 'gehan' (n at risk)."""
    all_times, times_g, events_g, risk_g = _event_tables(table, groups)
    k = len(groups)
    observed = np.zeros(k)
    expected = np.zeros(k)
    variance = np.zeros((k, k))
    for j, instant in enumerate(all_times):
        n_i = np.array([risk_g[g][j] for g in range(k)], dtype=float)
        d_i = np.array(
            [np.sum((times_g[g] == instant) & (events_g[g] == 1)) for g in range(k)],
            dtype=float,
        )
        n = float(n_i.sum())
        d = float(d_i.sum())
        w = n if weight == "gehan" else 1.0
        if d > 0 and n > 0:
            observed += w * d_i
            expected += w * n_i * d / n
            if n > 1:
                factor = w * w * d * (n - d) / (n - 1.0)
                for a in range(k):
                    for b in range(k):
                        variance[a, b] += factor * (n_i[a] / n) * (
                            (1.0 if a == b else 0.0) - n_i[b] / n
                        )

    df = k - 1
    if df < 1:
        return float("nan"), float("nan"), 0, observed, expected
    diff = observed[:df] - expected[:df]
    cov = variance[:df, :df]
    try:
        chi2 = float(diff @ np.linalg.solve(cov, diff))
    except np.linalg.LinAlgError:
        chi2 = float("nan")
    if not math.isfinite(chi2) or chi2 < 0:
        p_value = float("nan")
        chi2 = float("nan") if not math.isfinite(chi2) else max(chi2, 0.0)
    else:
        p_value = float(stats.chi2.sf(chi2, df))
    return chi2, p_value, df, observed, expected


def _holm(p_values: Sequence[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p[index]) if math.isfinite(p[index]) else float("nan")
        running = max(running, value) if math.isfinite(value) else running
        adjusted[index] = running if math.isfinite(value) else float("nan")
    return adjusted.tolist()


def _bonferroni(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    return [min(1.0, float(p) * m) if math.isfinite(float(p)) else float("nan") for p in p_values]


def _curves_cross(a: KMCurve, b: KMCurve) -> bool:
    times = np.unique(np.concatenate([a.times, b.times, [0.0]]))
    signs = []
    for t in times:
        delta = a.survival_at(float(t)) - b.survival_at(float(t))
        if abs(delta) < 1e-15:
            continue
        signs.append(1 if delta > 0 else -1)
    return any(s1 != s2 for s1, s2 in zip(signs, signs[1:]))


def _hazard_ratios(table: SurvivalTable, group_a: str, group_b: str) -> dict[str, Any]:
    """Log-rank (O/E) and Mantel–Haenszel hazard ratios, group_a / group_b."""
    chi2, p_value, df, observed, expected = _weighted_logrank(
        table, [group_a, group_b], weight="logrank"
    )
    o_a, o_b = float(observed[0]), float(observed[1])
    e_a, e_b = float(expected[0]), float(expected[1])
    # A zero observed count makes O/E undefined (division by zero or a
    # ratio of 0). Prism and R leave that hazard ratio undefined.
    if e_a <= 0 or e_b <= 0 or o_a <= 0 or o_b <= 0:
        logrank_hr = float("nan")
        logrank_se = float("nan")
    else:
        logrank_hr = (o_a / e_a) / (o_b / e_b)
        logrank_se = math.sqrt(1.0 / e_a + 1.0 / e_b)

    all_times, times_g, events_g, risk_g = _event_tables(table, [group_a, group_b])
    numer = 0.0
    denom = 0.0
    var_num = 0.0
    for j, instant in enumerate(all_times):
        n1, n2 = float(risk_g[0][j]), float(risk_g[1][j])
        n = n1 + n2
        d1 = float(np.sum((times_g[0] == instant) & (events_g[0] == 1)))
        d2 = float(np.sum((times_g[1] == instant) & (events_g[1] == 1)))
        d = d1 + d2
        if n <= 0:
            continue
        numer += d1 * n2 / n
        denom += d2 * n1 / n
        if n > 1:
            var_num += n1 * n2 * d * (n - d) / (n * n * (n - 1.0))
    # A zero observed count in either group leaves the Mantel–Haenszel
    # ratio undefined, whichever group is listed first.
    if numer <= 0 or denom <= 0 or o_a <= 0 or o_b <= 0:
        mh_hr = float("nan")
        mh_se = float("nan")
    else:
        mh_hr = numer / denom
        mh_se = math.sqrt(var_num / (numer * denom))

    def _ci(hr: float, se: float) -> tuple[float, float]:
        if not math.isfinite(hr) or hr <= 0 or not math.isfinite(se):
            return float("nan"), float("nan")
        log_hr = math.log(hr)
        return math.exp(log_hr - _Z95 * se), math.exp(log_hr + _Z95 * se)

    lr_low, lr_high = _ci(logrank_hr, logrank_se)
    mh_low, mh_high = _ci(mh_hr, mh_se)
    return {
        "group_a": group_a,
        "group_b": group_b,
        "logrank_hr": logrank_hr,
        "logrank_hr_low": lr_low,
        "logrank_hr_high": lr_high,
        "logrank_hr_reciprocal": (1.0 / logrank_hr) if logrank_hr else float("nan"),
        "mantel_haenszel_hr": mh_hr,
        "mantel_haenszel_hr_low": mh_low,
        "mantel_haenszel_hr_high": mh_high,
        "mantel_haenszel_hr_reciprocal": (1.0 / mh_hr) if mh_hr else float("nan"),
        "limits": HAZARD_RATIO_LIMITS,
        "logrank_chi2": chi2,
        "logrank_p": p_value,
        "df": df,
    }


# ------------------------------------------------------------------
# Result
# ------------------------------------------------------------------


def _fmt_median(value: float | None) -> str:
    return "undefined" if value is None else f"{value:g}"


def _fmt_ci(low: float | None, high: float | None) -> str:
    left = "undefined" if low is None else f"{low:g}"
    right = "undefined" if high is None else f"{high:g}"
    return f"{left} to {right}"


def _fmt_hr(hr: float, low: float, high: float) -> str:
    if not math.isfinite(hr):
        return "undefined"
    low_text = f"{low:.6g}" if math.isfinite(low) else "undefined"
    high_text = f"{high:.6g}" if math.isfinite(high) else "undefined"
    return f"{hr:.6g} ({low_text} to {high_text})"


@dataclass
class SurvivalResult:
    """Numbers of one survival analysis. Duck-types the fields figures and provenance read."""

    table: SurvivalTable
    curves: list[KMCurve]
    test: str  # "logrank" or "gehan_breslow_wilcoxon"
    method: str
    selection: str
    decision_path: str
    chi_square: float
    p_value: float
    df: int
    pairs: list[PairResult]
    hazard_ratios: dict[str, Any] | None
    pairwise_adjust: str
    notes: list[str]
    summary: list[list[str]]
    alpha: float = 0.05
    omnibus_test: str | None = None
    omnibus_statistic: float | None = None
    omnibus_p: float | None = None
    omnibus_df: tuple[float, float] | None = None
    auto_method: str = "Log-rank"
    auto_reason: str = ""
    data_type: str = ""
    control_group: str | None = None
    grouped: Any = None
    log_ratios: bool = False
    cautions: list[str] = field(default_factory=list)
    normality_test: str = ""
    normality_pvalues: dict[str, float] = field(default_factory=dict)
    all_normal: bool = False
    variance_test: str | None = None
    variance_p: float | None = None
    equal_variance: bool | None = None
    p_exact: bool | None = None
    ordinal: bool = False
    letters: dict[str, str] = field(default_factory=dict)
    paired_rows: int | None = None
    excluded_rows: int = 0
    sphericity_epsilon: float | None = None

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for pair in self.pairs:
            rows.append({
                "Group A": pair.group_a,
                "Group B": pair.group_b,
                "Test": pair.test_name,
                "Statistic": pair.statistic,
                "p-value": pair.p_value,
                "Significance": pair.stars,
            })
        columns = ["Group A", "Group B", "Test", "Statistic", "p-value", "Significance"]
        return pd.DataFrame(rows, columns=columns)

    @property
    def pair_tuples(self) -> list[tuple[str, str]]:
        return [(pair.group_a, pair.group_b) for pair in self.pairs]


def _test_key(value: Any) -> str:
    text = str(value or "logrank").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "logrank": "logrank",
        "log_rank": "logrank",
        "mantel_cox": "logrank",
        "mantel_haenszel": "logrank",
        "gehan": "gehan_breslow_wilcoxon",
        "gehan_breslow": "gehan_breslow_wilcoxon",
        "gehan_breslow_wilcoxon": "gehan_breslow_wilcoxon",
        "wilcoxon": "gehan_breslow_wilcoxon",
        "gehan_wilcoxon": "gehan_breslow_wilcoxon",
    }
    if text in {"cox", "cox_ph", "multivariable_cox"}:
        raise ValueError(COX_UNSUPPORTED)
    if text not in aliases:
        raise ValueError(
            "survival_test must be 'logrank' or 'gehan_breslow_wilcoxon'; "
            f"got {value!r}."
        )
    return aliases[text]


def _adjust_key(value: Any) -> str:
    text = str(value or "holm").strip().lower()
    if text in {"holm", "bonferroni"}:
        return text
    raise ValueError("survival_pairwise must be 'holm' or 'bonferroni'.")


def _test_label(key: str) -> str:
    return "Log-rank" if key == "logrank" else "Gehan–Breslow–Wilcoxon"


def analyze_table(
    table: SurvivalTable,
    *,
    test: str = "logrank",
    pairwise: str = "holm",
    alpha: float = 0.05,
) -> SurvivalResult:
    """Kaplan–Meier, the chosen test, medians, and two-group hazard ratios."""
    test_key = _test_key(test)
    adjust = _adjust_key(pairwise)
    weight = "gehan" if test_key == "gehan_breslow_wilcoxon" else "logrank"
    curves = []
    notes: list[str] = []
    for name in table.groups:
        members = [row for row in table.rows if row.group == name]
        curve = kaplan_meier([row.time for row in members], [row.event for row in members], name)
        curves.append(curve)
        notes.extend(curve.notes)

    chi2, p_value, df, _obs, _exp = _weighted_logrank(table, table.groups, weight=weight)
    label = _test_label(test_key)
    pairs: list[PairResult] = []
    hazard = None
    if len(table.groups) == 2:
        a, b = table.groups
        hazard = _hazard_ratios(table, a, b)
        notes.append(HAZARD_RATIO_LIMITS)
        zero_event = [curve.group for curve in curves if curve.events == 0]
        if zero_event:
            names = ", ".join(zero_event)
            notes.append(
                f"Hazard ratio is undefined: group {names} has 0 events."
            )
        elif not math.isfinite(hazard["logrank_hr"]) or not math.isfinite(hazard["mantel_haenszel_hr"]):
            notes.append("Hazard ratio is undefined for these two groups.")
        curve_a = next(c for c in curves if c.group == a)
        curve_b = next(c for c in curves if c.group == b)
        if _curves_cross(curve_a, curve_b):
            notes.append(
                f"The survival curves of {a} and {b} cross; a single hazard ratio is not meaningful."
            )
        pairs.append(PairResult(a, b, label, chi2, p_value, _stars(p_value, alpha)))
        method = label
        path = f"2 groups → {label}"
        omnibus_test = None
        omnibus_stat = None
        omnibus_p = None
        omnibus_df = None
    else:
        method = label
        path = f"{len(table.groups)} groups → {label}"
        omnibus_test = label
        omnibus_stat = chi2
        omnibus_p = p_value
        omnibus_df = (float(df), float("nan"))
        if math.isfinite(p_value) and p_value < alpha:
            raw_pairs = []
            raw_p = []
            for a, b in combinations(table.groups, 2):
                stat, p_raw, _df, _o, _e = _weighted_logrank(table, [a, b], weight=weight)
                raw_pairs.append((a, b, stat, p_raw))
                raw_p.append(p_raw)
            adjusted = _holm(raw_p) if adjust == "holm" else _bonferroni(raw_p)
            corr = "Holm" if adjust == "holm" else "Bonferroni"
            method = f"{label} + {corr}"
            path += f" → pairwise {corr}"
            for (a, b, stat, _p_raw), p_adj in zip(raw_pairs, adjusted):
                pairs.append(PairResult(a, b, f"{label} ({corr})", stat, p_adj, _stars(p_adj, alpha)))
        else:
            notes.append(
                "Pairwise survival comparisons run only after a significant overall test."
            )

    summary = _summary(table, curves, label, chi2, p_value, df, pairs, hazard, notes, adjust)
    selection = "Auto" if test_key == "logrank" else "User"
    return SurvivalResult(
        table=table,
        curves=curves,
        test=test_key,
        method=method,
        selection=selection,
        decision_path=path,
        chi_square=chi2,
        p_value=p_value,
        df=df,
        pairs=pairs,
        hazard_ratios=hazard,
        pairwise_adjust=adjust,
        notes=notes,
        summary=summary,
        alpha=alpha,
        omnibus_test=omnibus_test,
        omnibus_statistic=omnibus_stat,
        omnibus_p=omnibus_p,
        omnibus_df=omnibus_df,
        auto_method="Log-rank",
        cautions=list(notes),
    )


def _summary(
    table: SurvivalTable,
    curves: list[KMCurve],
    label: str,
    chi2: float,
    p_value: float,
    df: int,
    pairs: list[PairResult],
    hazard: dict[str, Any] | None,
    notes: list[str],
    adjust: str,
) -> list[list[str]]:
    rows: list[list[str]] = [
        ["Layout", "Long table" if table.layout == "long" else "Prism survival table"],
        ["Event code", f"{table.event_code} = event, {table.censor_code} = censored"],
        ["Test", label],
        ["Chi-square", f"{chi2:.6g}" if math.isfinite(chi2) else "undefined"],
        ["DF", str(df)],
        ["P value", f"{p_value:.6g}" if math.isfinite(p_value) else "undefined"],
    ]
    if table.time_unit:
        rows.insert(1, ["Time unit", table.time_unit])
    for curve in curves:
        rows.append([f"{curve.group} n", str(curve.n)])
        rows.append([f"{curve.group} events", str(curve.events)])
        rows.append([f"{curve.group} censored", str(curve.censored)])
        rows.append([f"{curve.group} median survival", _fmt_median(curve.median)])
        rows.append([
            f"{curve.group} median 95% CI (complementary log-log)",
            _fmt_ci(curve.median_low, curve.median_high),
        ])
    if hazard is not None:
        a, b = hazard["group_a"], hazard["group_b"]
        rows.append([
            f"Hazard ratio log-rank ({a}/{b})",
            _fmt_hr(hazard["logrank_hr"], hazard["logrank_hr_low"], hazard["logrank_hr_high"]),
        ])
        rows.append([
            f"Hazard ratio Mantel–Haenszel ({a}/{b})",
            _fmt_hr(
                hazard["mantel_haenszel_hr"],
                hazard["mantel_haenszel_hr_low"],
                hazard["mantel_haenszel_hr_high"],
            ),
        ])
        rows.append(["Hazard ratio limits", HAZARD_RATIO_LIMITS])
    if pairs and len(curves) > 2:
        rows.append(["Pairwise correction", "Holm" if adjust == "holm" else "Bonferroni"])
        for pair in pairs:
            rows.append([
                f"{pair.group_a} vs {pair.group_b}",
                f"P = {pair.p_value:.6g}" if math.isfinite(pair.p_value) else "P undefined",
            ])
    for note in notes:
        rows.append(["Note", note])
    return rows


# ------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------


def _step_xy(curve: KMCurve) -> tuple[np.ndarray, np.ndarray]:
    xs = [0.0]
    ys = [100.0]
    last = 100.0
    for t, s in zip(curve.times, curve.survival):
        xs.extend([float(t), float(t)])
        ys.extend([last, 100.0 * float(s)])
        last = 100.0 * float(s)
    return np.array(xs), np.array(ys)


def plot_survival(
    result: SurvivalResult,
    config: PrismConfig | None = None,
    *,
    ci_band: bool = False,
    median_line: bool = False,
) -> Figure:
    """Step curves, censor ticks and an at-risk table. CI band and median line default off."""
    from .plot_engine import new_figure, style_for

    config = config or PrismConfig()
    look = look_for(config)
    colors = list(config.palette) or ["#8C9199", "#3A6FB0", "#D65F3C"]
    n_groups = len(result.curves)
    height = config.fig_height + 0.28 * n_groups + 0.45
    with style_for(config):
        fig, ax = new_figure((config.fig_width, height), dpi=config.dpi)
        fig.subplots_adjust(bottom=0.18 + 0.06 * n_groups)
        max_t = max(float(curve._times.max()) for curve in result.curves)
        for index, curve in enumerate(result.curves):
            color = colors[index % len(colors)]
            xs, ys = _step_xy(curve)
            ax.plot(xs, ys, color=color, lw=look.line_width,
                    label=curve.group, solid_capstyle="butt")
            if ci_band and curve.times.size:
                # Pointwise complementary log-log intervals, not a simultaneous band.
                # Stop where the interval is undefined (S(t) = 0); do not invent 0–100%.
                band_x = [0.0]
                low = [100.0]
                high = [100.0]
                for t, lo, hi in zip(curve.times, curve.lower, curve.upper):
                    if not math.isfinite(lo) or not math.isfinite(hi):
                        # Keep the last defined interval through the drop.
                        # step="post" holds each value only until the next x.
                        if band_x[-1] < float(t):
                            band_x.append(float(t))
                            low.append(low[-1])
                            high.append(high[-1])
                        break
                    band_x.append(float(t))
                    low.append(100.0 * float(lo))
                    high.append(100.0 * float(hi))
                if len(band_x) > 1:
                    ax.fill_between(
                        band_x, low, high, step="post", color=color, alpha=0.18, linewidth=0
                    )
            for t in curve.censor_times:
                y = 100.0 * curve.survival_at(float(t))
                ax.plot([t, t], [y - 2.2, y + 2.2], color=color, lw=1.0, solid_capstyle="butt")
            if median_line and curve.median is not None:
                ax.plot([0.0, curve.median], [50.0, 50.0], color=color, lw=0.8, ls=":")
                ax.plot([curve.median, curve.median], [0.0, 50.0], color=color, lw=0.8, ls=":")
        ax.set_xlim(0.0, max_t * 1.04 if max_t > 0 else 1.0)
        ax.set_ylim(0.0, 100.0)
        ax.set_xlabel(config.x_label or (f"Time ({config.survival_time_unit})"
                                         if getattr(config, "survival_time_unit", "") else "Time"))
        ax.set_ylabel(config.y_label if config.y_label not in ("", "Value") else "Survival (%)")
        if config.title:
            ax.set_title(config.title)
        ax.legend(frameon=False, loc="upper right")

        tick_times = _at_risk_times(result, max_t)
        table_ax = fig.add_axes([0.12, 0.04, 0.78, 0.06 + 0.045 * n_groups])
        table_ax.set_axis_off()
        cell = [["At risk"] + [f"{t:g}" for t in tick_times]]
        for curve in result.curves:
            cell.append([curve.group] + [str(curve.at_risk_at(t)) for t in tick_times])
        drawn = table_ax.table(cellText=cell, loc="center", cellLoc="center")
        drawn.auto_set_font_size(False)
        drawn.set_fontsize(7)
        drawn.scale(1.0, 1.15)
    return fig


def _at_risk_times(result: SurvivalResult, max_t: float) -> list[float]:
    marks = [0.0]
    if max_t <= 0:
        return marks
    for fraction in (0.25, 0.5, 0.75, 1.0):
        marks.append(max_t * fraction)
    # Unique, keep order
    out: list[float] = []
    for t in marks:
        if not out or abs(t - out[-1]) > 1e-12:
            out.append(t)
    return out


def survival_provenance(config: Any, result: SurvivalResult) -> dict[str, Any]:
    """Single-figure provenance: existing keys plus survival_test, censor_code, time_unit."""
    from .provenance import analysis_provenance

    info = analysis_provenance(config, result)
    info["preset"] = "survival"
    info["survival_test"] = result.test
    info["censor_code"] = f"{result.table.event_code}=event,{result.table.censor_code}=censored"
    unit = str(getattr(config, "survival_time_unit", "") or result.table.time_unit or "")
    if unit:
        info["time_unit"] = unit
    info["test"] = result.method
    info["test_choice"] = "auto" if result.test == "logrank" else "user"
    info.pop("paired", None)
    info.pop("comparisons", None)
    return info


def rebuild_survival_figure(table: Any, config: PrismConfig | None = None) -> Figure:
    """Redraw from the stored subject table, whose Event column is already 1/0.

    Export keeps the original event and censor codes on the settings, but the
    stored table has already been recoded. Reading it again with those original
    codes would refuse the table or swap events and censoring.
    """
    config = config or PrismConfig()
    parsed, result, figure, _config = run_survival(
        table,
        replace(config, survival_event_code=1, survival_censor_code=0),
        plot=True,
    )
    parsed.event_code = int(getattr(config, "survival_event_code", 1))
    parsed.censor_code = int(getattr(config, "survival_censor_code", 0))
    result.table = parsed
    if figure is not None:
        attach(figure, survival_provenance(config, result))
        return figure
    raise ValueError("Survival rebuild did not draw a figure.")


def run_survival(
    table: Any,
    config: PrismConfig | None = None,
    *,
    plot: bool = True,
) -> tuple[SurvivalTable, SurvivalResult, Figure | None, PrismConfig]:
    """Read, analyse and optionally draw one survival table."""
    config = config or PrismConfig()
    if getattr(config, "survival_cox", False):
        raise ValueError(COX_UNSUPPORTED)
    parsed = read_survival_table(
        table,
        event_code=int(getattr(config, "survival_event_code", 1)),
        censor_code=int(getattr(config, "survival_censor_code", 0)),
        time_unit=str(getattr(config, "survival_time_unit", "") or ""),
    )
    result = analyze_table(
        parsed,
        test=getattr(config, "survival_test", "logrank"),
        pairwise=getattr(config, "survival_pairwise", "holm"),
        alpha=float(getattr(config, "alpha", 0.05)),
    )
    figure = None
    if plot:
        figure = plot_survival(
            result,
            config,
            ci_band=bool(getattr(config, "survival_ci_band", False)),
            median_line=bool(getattr(config, "survival_median_line", False)),
        )
        attach(figure, survival_provenance(config, result))
    return parsed, result, figure, config


def analyze_survival(*_args: Any, **_kwargs: Any) -> Any:
    """Placeholder so ``from xstars.survival import analyze_survival`` stays stable.

    The public entry is ``xstars.api.analyze_survival``.
    """
    from .api import analyze_survival as api_analyze_survival

    return api_analyze_survival(*_args, **_kwargs)
