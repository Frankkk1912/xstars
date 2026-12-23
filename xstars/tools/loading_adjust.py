"""Even out the next gel from the first blot's loading control, from 1.9.

BCA makes the lanes equal on paper. The loading control on the first blot shows
what was really loaded, and a sample that came out weak or strong can be loaded
with more or less of the same mix on the next gel:

    new volume = old volume × reference signal ÷ sample signal

That is only as good as the signal it is based on, so the module holds back
where a correction would do harm:

- Small differences are blot noise. After a correction the lanes differ by about
  the noise of the blots used (one blot's noise ÷ √blots), so differences within
  a tolerance are left alone, and blots that disagree change nothing.
- A saturated band hides differences. Lanes of one pooled sample at known loads
  (columns headed ``10 µg``, ``20 µg``…) on the same blot turn signals into µg.
- A treatment can change the loading control itself. A whole group standing apart
  from the others is reported, not taken for a loading error.

The result only says what to pipette. The next blot's statistics still divide
the target by the loading control of that blot. Plain numpy and pandas.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

MEDIAN = ""  # the reference: the median sample, else a sample's name
TOLERANCE_ONE_BLOT = 20.0  # %
TOLERANCE_MORE_BLOTS = 10.0  # %
MAX_FOLD = 2.0  # further off than this is not a loading error to pipette away
GROUP_FOLD = 1.2  # a whole group this far from the others is reported
MIN_SERIES = 3  # loads of the dilution series

_LOAD = re.compile(r"^(\d+(?:\.\d+)?)\s*[µμu]g$", re.IGNORECASE)
_REPLICATE = re.compile(r"[\s_\-#.(]*\d+\)?$")
_ROW_NAMES = {"", "none", "nan", "blot", "membrane", "gel", "膜"}


@dataclass
class ControlSignals:
    """Loading-control signals: one row per blot, one column per sample."""

    samples: list[str]
    values: np.ndarray  # blots × samples; NaN where there is no usable value
    loads: np.ndarray = field(default_factory=lambda: np.array([]))  # µg, ascending
    series: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))  # blots × loads

    @property
    def blots(self) -> int:
        return int(self.values.shape[0])


@dataclass
class AdjustSettings:
    """How the next gel is loaded."""

    reference: str = MEDIAN
    tolerance: float = TOLERANCE_ONE_BLOT  # %; differences within it are left alone
    lane_volume: float = 10.0  # µL of mix loaded per lane on the first gel
    concentration: float = 2.0  # µg/µL protein in the mix
    max_volume: float = 20.0  # µL a well holds

    def check(self) -> AdjustSettings:
        for name, label, low, high in (
            ("tolerance", "No change within", 0, 50),
            ("lane_volume", "Lane volume", 0.1, 1000),
            ("concentration", "Mix protein", 0.001, 100),
            ("max_volume", "Well holds", 0.1, 1000),
        ):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not low <= value <= high):
                raise ValueError(f"{label} must be a number between {low:g} and {high:g}.")
        if self.lane_volume > self.max_volume:
            raise ValueError("The lane volume is more than a well holds.")
        return self


@dataclass
class AdjustedLoading:
    """What to load on the next gel, and what to know before doing so."""

    rows: pd.DataFrame  # one row per sample
    notes: list[str]
    warnings: list[str]

    def values(self) -> list[list[Any]]:
        frame = self.rows.astype(object).where(self.rows.notna(), None)
        return [list(frame.columns), *frame.values.tolist()]

    def block(self) -> list[list[Any]]:
        """Title, warnings, table and notes as one rectangle for a sheet."""
        lines = [["Loading Control Adjustment"]]
        lines += [["Warning", text] for text in self.warnings]
        lines += [["Note", text] for text in self.notes]
        lines += [[], *self.values()]
        width = max(len(line) for line in lines)
        return [[*line, *[None] * (width - len(line))] for line in lines]


def default_tolerance(blots: int) -> float:
    return TOLERANCE_MORE_BLOTS if blots > 1 else TOLERANCE_ONE_BLOT


def _number(cell: Any) -> float:
    try:
        value = float(cell)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) and value > 0 else math.nan


def read_signals(table: Sequence[Sequence[Any]]) -> ControlSignals:
    """Signals from a selection: sample names in the first row, then a row per blot.

    Columns headed by a load with its unit (``10 µg``) are the dilution series.
    A column of row names (no header, or ``Blot``) is skipped.
    """
    if len(table) < 2:
        raise ValueError(
            "Select the sample names and at least one row of loading control signals."
        )
    headers = [str("" if cell is None else cell).strip() for cell in table[0]]
    body = [row for row in table[1:] if any(cell not in (None, "") for cell in row)]
    grid = np.array([[_number(cell) for cell in row] for row in body], dtype=float)
    grid = grid.reshape(len(body), len(headers))

    samples, columns = [], []
    by_load: dict[float, list[int]] = {}
    for index, header in enumerate(headers):
        load = _LOAD.match(header)
        if load:
            if float(load[1]) > 0:
                by_load.setdefault(float(load[1]), []).append(index)
        elif header.casefold() in _ROW_NAMES:
            if index and np.isfinite(grid[:, index]).any():
                raise ValueError(f"Column {index + 1} has signals but no sample name.")
        else:
            samples.append(header)
            columns.append(index)
    if len(samples) < 2:
        raise ValueError("Select at least two samples, one column each.")
    repeated = sorted({name for name in samples if samples.count(name) > 1})
    if repeated:
        raise ValueError(
            f"Each sample needs its own name; repeated: {', '.join(repeated)}. "
            "Blots of the same samples go in rows, one under another."
        )
    values = grid[:, columns]
    has_data = np.isfinite(values).any(axis=1)
    if not has_data.any():
        raise ValueError("No loading control signals above zero in the selection.")
    for row in np.flatnonzero(has_data):
        if np.isfinite(values[row]).sum() * 2 <= len(samples):
            raise ValueError(
                f"Row {row + 1} has signals for half of the samples or fewer. "
                "Signals are compared within a blot, so each row must be one blot "
                "with all the samples."
            )
    if by_load and len(by_load) < MIN_SERIES:
        raise ValueError(f"A dilution series needs at least {MIN_SERIES} loads.")
    loads = np.array(sorted(by_load))
    series = np.full((len(body), len(loads)), math.nan)
    for position, load in enumerate(loads):
        lanes = grid[:, by_load[load]]
        for row in range(len(body)):
            seen = lanes[row][np.isfinite(lanes[row])]
            if seen.size:
                series[row, position] = seen.mean()
    return ControlSignals(samples, values[has_data], loads, series[has_data])


def _to_load(
    signals: np.ndarray, loads: np.ndarray, series: np.ndarray, blot: int
) -> np.ndarray:
    """µg for each signal; NaN outside the dilution series.

    Straight lines between neighbouring loads. The curve ends where the signal
    stops rising: beyond that a band says nothing about the load.
    """
    keep = np.isfinite(series)
    x, y = loads[keep], series[keep]
    rising = np.flatnonzero(np.diff(y) <= 0)
    end = int(rising[0]) + 1 if rising.size else len(y)
    x, y = x[:end], y[:end]
    if len(x) < MIN_SERIES:
        raise ValueError(
            f"Blot {blot}: the dilution series does not rise over at least {MIN_SERIES} "
            "loads. The loading control is saturated; use lower loads or a shorter exposure."
        )
    out = np.interp(signals, y, x)
    out[~((signals >= y[0]) & (signals <= y[-1]))] = math.nan
    return out


def _steepness(load: float, loads: np.ndarray, series: np.ndarray) -> float:
    """Relative signal change per relative load change at *load* (1 = proportional)."""
    low, high = load / 1.2, load * 1.2
    keep = np.isfinite(series)
    x, y = loads[keep], series[keep]
    low, high = max(low, x[0]), min(high, x[-1])
    if high <= low:
        return math.nan
    first, last = np.interp([low, high], x, y)
    return float(math.log(last / first) / math.log(high / low))


def _group_shifts(samples: list[str], signal: np.ndarray) -> list[str]:
    """Groups whose samples all stand apart from every other sample.

    A group is the samples whose names differ only in the closing number
    (Ctrl-1, Ctrl-2). With two groups only the higher one is named.
    """
    groups: dict[str, list[int]] = {}
    for index, name in enumerate(samples):
        if math.isfinite(signal[index]):
            groups.setdefault(_REPLICATE.sub("", name) or name, []).append(index)
    out = []
    measured = [index for members in groups.values() for index in members]
    for name, members in groups.items():
        others = [index for index in measured if index not in members]
        if len(members) < 2 or len(others) < 2:
            continue
        mine, rest = signal[members], signal[others]
        fold = float(np.median(mine) / np.median(rest))
        if mine.min() > rest.max() and fold > GROUP_FOLD:
            out.append(f"{name} is {100 * (fold - 1):.0f}% higher than the other samples")
        elif mine.max() < rest.min() and fold < 1 / GROUP_FOLD and len(groups) > 2:
            out.append(f"{name} is {100 * (1 - fold):.0f}% lower than the other samples")
    return out


def adjust_loading(signals: ControlSignals, settings: AdjustSettings) -> AdjustedLoading:
    """The next gel's volumes for every sample of *signals*."""
    settings.check()
    samples = signals.samples
    reference = settings.reference
    if reference != MEDIAN and reference not in samples:
        raise ValueError(f"The reference sample {reference!r} is not in the selection.")

    # Each blot has its own exposure, so signals become relative to the
    # reference within the blot before blots are averaged.
    relative = np.full_like(signals.values, math.nan)
    outside = np.zeros(len(samples), dtype=bool)
    flat = False
    for blot in range(signals.blots):
        amount = signals.values[blot].copy()
        if signals.loads.size:
            converted = _to_load(amount, signals.loads, signals.series[blot], blot + 1)
            outside |= np.isfinite(amount) & ~np.isfinite(converted)
            amount = converted
        seen = amount[np.isfinite(amount)]
        if not seen.size:
            continue
        base = float(np.median(seen)) if reference == MEDIAN else amount[samples.index(reference)]
        if not math.isfinite(base):
            continue
        relative[blot] = amount / base
        if signals.loads.size and _steepness(base, signals.loads, signals.series[blot]) < 0.5:
            flat = True
    if not np.isfinite(relative).any():
        if signals.loads.size:
            raise ValueError("The samples' signals are outside the dilution series.")
        raise ValueError("The reference sample has no signal on any blot.")

    tolerance = settings.tolerance / 100
    signal = np.full(len(samples), math.nan)
    cv = np.full(len(samples), math.nan)
    factor = np.full(len(samples), math.nan)
    reasons: list[list[str]] = [[] for _ in samples]
    for index in range(len(samples)):
        logs = np.log(relative[:, index][np.isfinite(relative[:, index])])
        if not logs.size:
            reasons[index].append(
                "outside the dilution series" if outside[index] else "no signal")
            continue
        if logs.size < signals.blots:
            reasons[index].append(f"{logs.size} of {signals.blots} blots used")
        signal[index] = math.exp(logs.mean())
        spread = float(np.std(logs, ddof=1)) if logs.size > 1 else 0.0
        if logs.size > 1:
            values = np.exp(logs)
            cv[index] = float(np.std(values, ddof=1) / values.mean() * 100)
        off = signal[index]
        if off > MAX_FOLD or off < 1 / MAX_FOLD:
            reasons[index].append("more than 2-fold off: measure the protein again")
        elif abs(off - 1) <= tolerance + 1e-9:
            factor[index] = 1.0
            reasons[index].append("no change")
        elif spread > abs(math.log(off)):
            factor[index] = 1.0
            reasons[index].append("no change: the blots disagree")
        else:
            factor[index] = 1 / off

    usable = np.isfinite(factor)
    notes: list[str] = []
    scale, total = 1.0, settings.lane_volume
    if usable.any():
        total = float(np.nanmax(factor)) * settings.lane_volume
        if total > settings.max_volume:
            scale, total = settings.max_volume / total, settings.max_volume
            notes.append(
                f"A well holds {settings.max_volume:g} µL, so every sample is reduced "
                f"to {100 * scale:.0f}%."
            )
    total = round(total, 1)
    rows = []
    for index, name in enumerate(samples):
        mix = buffer = lane = None
        if usable[index]:
            mix = round(float(factor[index]) * settings.lane_volume * scale, 1)
            buffer, lane = round(max(total - mix, 0.0), 1), total
        row = [name, _finite(signal[index], 2)]
        if signals.blots > 1:
            row.append(_finite(cv[index], 1))
        rows.append([*row, _finite(factor[index], 2), mix, buffer, lane,
                     "; ".join(reasons[index])])
    columns = ["Sample", "Relative signal"]
    if signals.blots > 1:
        columns.append("CV of blots (%)")
    columns += ["Factor", "Mix (µL)", "1× loading buffer (µL)", "Total (µL)", "Note"]

    warnings = [
        f"{shift}. A treatment can change the loading control itself: check with a total "
        "protein stain or another loading control before loading by this table."
        for shift in _group_shifts(samples, signal)
    ]
    if flat:
        warnings.append(
            "The loading control is close to saturation at this load, so small errors in "
            "the signal become large ones in µg. Load less or expose for less time."
        )
    chosen = "the median sample" if reference == MEDIAN else reference
    basis = (
        "signals read as µg from the dilution series" if signals.loads.size
        else "signals taken as proportional to the load (no dilution series)"
    )
    protein = settings.lane_volume * settings.concentration * scale
    notes = [
        f"{signals.blots} blot{'s' if signals.blots > 1 else ''}, relative to {chosen}; {basis}; "
        f"differences within {settings.tolerance:g}% left alone.",
        f"Unchanged samples carry {protein:.3g} µg per lane.",
        *notes,
        "To make a new mix from the lysate instead, multiply the sample's µL in the BCA "
        "loading table by its factor and take the difference from the diluent.",
        "The next blot still needs target ÷ its own loading control. Do not use these "
        "signals in its statistics.",
    ]
    return AdjustedLoading(pd.DataFrame(rows, columns=columns), notes, warnings)


def _finite(value: float, digits: int) -> float | None:
    return float(round(float(value), digits)) if math.isfinite(value) else None
