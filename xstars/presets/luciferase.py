"""Dual luciferase reporter preset (from 1.8).

Each column holds one group's wells: firefly readings in the top half and
the Renilla readings of the same wells, in the same order, in the bottom
half (the layout the WB preset uses for a reference protein). Each well's
firefly / Renilla ratio is divided by the mean ratio of the control.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import ExperimentPreset
from . import BasePreset, PresetOptions, register_preset, split_target_reference


@dataclass
class LuciferaseOptions(PresetOptions):
    """Only the control group; firefly rows always come first."""


def well_ratios(df: pd.DataFrame, mode: str = "Dual luciferase") -> pd.DataFrame:
    """Firefly / Renilla for every well, one column per group."""
    ratios: dict[str, np.ndarray] = {}
    for column in df.columns:
        firefly, renilla = split_target_reference(df[column], len(df), mode)
        bad = np.flatnonzero(renilla <= 0)
        if bad.size:
            raise ValueError(
                f"Renilla readings must be greater than 0, but well {bad[0] + 1} "
                f"of '{column}' is {renilla[bad[0]]:g}."
            )
        ratios[column] = firefly / renilla
    rows = max((len(v) for v in ratios.values()), default=0)
    return pd.DataFrame({
        column: np.pad(values, (0, rows - len(values)), constant_values=np.nan)
        for column, values in ratios.items()
    })


@register_preset(ExperimentPreset.LUCIFERASE)
class LuciferasePreset(BasePreset):

    @property
    def description(self) -> str:
        return "Dual luciferase reporter: firefly / Renilla relative to control"

    @property
    def default_y_label(self) -> str:
        return "Relative luciferase activity"

    def validate_input(self, df: pd.DataFrame, options: PresetOptions) -> None:
        if options.control_group and options.control_group not in df.columns:
            raise ValueError(
                f"Control group '{options.control_group}' not found in data columns: "
                f"{list(df.columns)}"
            )

    def transform(self, df: pd.DataFrame, options: PresetOptions) -> pd.DataFrame:
        self.validate_input(df, options)
        ratios = well_ratios(df)
        control = options.control_group or ratios.columns[0]
        mean = ratios[control].dropna().mean()
        if not np.isfinite(mean) or mean <= 0:
            raise ValueError(f"Control '{control}' has no firefly / Renilla ratio to divide by.")
        return ratios / mean
