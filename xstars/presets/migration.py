"""Migration, invasion and colony formation preset (from 1.8).

Three readouts:

- Count: the values as entered (migrated or invaded cells per field, colonies
  per well), for a figure and statistics on the counts themselves.
- Relative: each value as a percent of the control's mean.
- Wound closure: a scratch assay. Each column holds the wound areas (or
  widths) at 0 h in the top half and the same wounds, in the same order, at
  the later time in the bottom half; closure (%) = (A0 - At) / A0 x 100.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import CountReadout, ExperimentPreset
from . import BasePreset, PresetOptions, register_preset, split_target_reference

_Y_LABELS = {
    CountReadout.COUNT: "Count",
    CountReadout.RELATIVE: "Relative to control (%)",
    CountReadout.CLOSURE: "Wound closure (%)",
}


@dataclass
class MigrationOptions(PresetOptions):
    readout: CountReadout = CountReadout.COUNT


def wound_closure(df: pd.DataFrame) -> pd.DataFrame:
    """(A0 - At) / A0 x 100 per wound, one column per group."""
    closure: dict[str, np.ndarray] = {}
    for column in df.columns:
        start, later = split_target_reference(df[column], len(df), "Wound closure")
        bad = np.flatnonzero(start <= 0)
        if bad.size:
            raise ValueError(
                f"Wound areas at 0 h must be greater than 0, but wound {bad[0] + 1} "
                f"of '{column}' is {start[bad[0]]:g}."
            )
        closure[column] = (start - later) / start * 100.0
    rows = max((len(v) for v in closure.values()), default=0)
    return pd.DataFrame({
        column: np.pad(values, (0, rows - len(values)), constant_values=np.nan)
        for column, values in closure.items()
    })


@register_preset(ExperimentPreset.MIGRATION)
class MigrationPreset(BasePreset):

    def __init__(self) -> None:
        self._readout = CountReadout.COUNT

    @property
    def description(self) -> str:
        return "Migration, invasion and colony counts, or wound closure"

    @property
    def default_y_label(self) -> str:
        return _Y_LABELS[self._readout]

    @staticmethod
    def _options(options: PresetOptions) -> MigrationOptions:
        return (
            options if isinstance(options, MigrationOptions)
            else MigrationOptions(**vars(options))
        )

    def validate_input(self, df: pd.DataFrame, options: PresetOptions) -> None:
        if options.control_group and options.control_group not in df.columns:
            raise ValueError(
                f"Control group '{options.control_group}' not found in data columns: "
                f"{list(df.columns)}"
            )

    def transform(self, df: pd.DataFrame, options: PresetOptions) -> pd.DataFrame:
        opts = self._options(options)
        self._readout = opts.readout
        self.validate_input(df, opts)
        if opts.readout is CountReadout.CLOSURE:
            return wound_closure(df)
        values = df.apply(pd.to_numeric, errors="coerce").astype(float)
        if opts.readout is CountReadout.COUNT:
            return values
        control = opts.control_group or df.columns[0]
        mean = values[control].dropna().mean()
        if not np.isfinite(mean) or mean == 0:
            raise ValueError(f"Control '{control}' has a mean of zero; cannot express as percent.")
        return values / mean * 100.0
