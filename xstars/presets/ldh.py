"""LDH release cytotoxicity preset (from 1.8).

Cytotoxicity (%) = (sample - spontaneous) / (maximum - spontaneous) x 100,
with the means of the spontaneous release (untreated cells) and maximum
release (lysed cells) columns, as in the CytoTox 96 and similar kits. A
medium-only blank, when chosen, is subtracted from every well first; it
cancels in the ratio but is left out of the figure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import ExperimentPreset
from . import BasePreset, PresetOptions, register_preset

# Names that mark a release column: a prefix (Maximum, Max release, Lysis,
# Triton X-100, 最大释放, Spontaneous, 自发释放) or a whole name (High, Low
# control), so that treatments such as "High dose" or "Low dose" never match.
_MAX = re.compile(r"^(max(imum|imal)?(?![a-z])|lys(is|ed)|triton|最大|裂解|high([\s_.-]*(control|ctrl))?$)")
_SPONTANEOUS = re.compile(r"^(spont|自发|low([\s_.-]*(control|ctrl))?$)")


def _guess(groups: list[str], pattern: re.Pattern[str]) -> str:
    for group in groups:
        if pattern.match(str(group).strip().lower()):
            return str(group)
    return ""


def guess_max_group(groups: list[str]) -> str:
    """The most likely maximum release column (Max, Lysis, 最大释放), or ""."""
    return _guess(groups, _MAX)


def guess_spontaneous_group(groups: list[str]) -> str:
    """The most likely spontaneous release column (Spontaneous, Low, 自发释放), or ""."""
    return _guess(groups, _SPONTANEOUS)


@dataclass
class LDHOptions(PresetOptions):
    """``control_group`` is the spontaneous release (untreated cells)."""

    max_group: str = ""
    blank_group: str = ""


@register_preset(ExperimentPreset.LDH)
class LDHPreset(BasePreset):

    @property
    def description(self) -> str:
        return "LDH release cytotoxicity between spontaneous and maximum release"

    @property
    def default_y_label(self) -> str:
        return "Cytotoxicity (%)"

    @staticmethod
    def _options(options: PresetOptions) -> LDHOptions:
        return options if isinstance(options, LDHOptions) else LDHOptions(**vars(options))

    def validate_input(self, df: pd.DataFrame, options: PresetOptions) -> None:
        opts = self._options(options)
        columns = list(df.columns)
        if not opts.max_group:
            raise ValueError(
                "LDH needs a maximum release column (cells lysed with the kit's "
                "lysis solution). Choose it under Maximum release."
            )
        for role, name in (
            ("Spontaneous release", opts.control_group),
            ("Maximum release", opts.max_group),
            ("Blank", opts.blank_group),
        ):
            if name and name not in columns:
                raise ValueError(f"{role} column '{name}' not found in data columns: {columns}")
        spontaneous = opts.control_group or columns[0]
        if spontaneous == opts.max_group:
            raise ValueError("Spontaneous and maximum release must be different columns.")
        if opts.blank_group in (spontaneous, opts.max_group):
            raise ValueError("The blank must be a column of its own.")

    def transform(self, df: pd.DataFrame, options: PresetOptions) -> pd.DataFrame:
        opts = self._options(options)
        self.validate_input(df, opts)
        spontaneous = opts.control_group or df.columns[0]
        values = df.apply(pd.to_numeric, errors="coerce").astype(float)
        blank = values[opts.blank_group].dropna().mean() if opts.blank_group else 0.0
        if np.isnan(blank):
            raise ValueError(f"Blank column '{opts.blank_group}' has no values.")
        values = values - blank
        low = values[spontaneous].dropna().mean()
        high = values[opts.max_group].dropna().mean()
        if np.isnan(low) or np.isnan(high):
            raise ValueError("Spontaneous and maximum release need at least one value each.")
        if high <= low:
            raise ValueError(
                f"Maximum release ({opts.max_group}, mean {high:g}) must be above "
                f"spontaneous release ({spontaneous}, mean {low:g})."
            )
        keep = [c for c in df.columns if c not in (opts.max_group, opts.blank_group)]
        return (values[keep] - low) / (high - low) * 100.0
