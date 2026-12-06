"""Recognise values that look like scores (ordinal data).

Injury, behaviour and histology scores take a few whole-number grades with
many ties. A t-test or ANOVA treats each step between grades as an equal,
continuous difference, so for such data XSTARS's Auto runs the rank tests.

Values look like scores when every value is a whole number or a half
(scales such as 0, 0.5, 1 ... are common), there are at most
``MAX_LEVELS`` different values, and at least half of all values repeat
another one. The last rule keeps small samples of counts, such as three
colony counts per group, continuous.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

MAX_LEVELS = 10
MIN_VALUES = 4


@dataclass(frozen=True)
class Levels:
    """The distinct values of data that look like scores."""

    values: tuple[float, ...]  # sorted

    def describe(self) -> str:
        """For example "5 distinct whole numbers, 0–4"."""
        whole = all(float(v).is_integer() for v in self.values)
        kind = "whole numbers" if whole else "values"
        low, high = (_fmt(v) for v in (self.values[0], self.values[-1]))
        return f"{len(self.values)} distinct {kind}, {low}–{high}"


def ordinal_levels(arrays: Iterable[np.ndarray]) -> Levels | None:
    """The grades of *arrays* when they look like scores, else None."""
    parts = [np.asarray(a, dtype=float).ravel() for a in arrays]
    values = np.concatenate(parts) if parts else np.array([])
    values = values[np.isfinite(values)]
    if values.size < MIN_VALUES:
        return None
    doubled = values * 2
    if not np.allclose(doubled, np.round(doubled), rtol=0, atol=1e-9):
        return None
    distinct = np.unique(np.round(doubled) / 2)
    if not 2 <= distinct.size <= MAX_LEVELS or distinct.size > values.size / 2:
        return None
    return Levels(tuple(float(v) for v in distinct))


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def frame_looks_ordinal(frame: Any) -> bool:
    """Whether the groups of a wide table (columns = groups) look like scores."""
    import pandas as pd

    columns = [pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)
               for c in frame.columns]
    return ordinal_levels(columns) is not None
