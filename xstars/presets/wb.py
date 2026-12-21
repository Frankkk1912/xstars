"""Western Blot preset — normalizes band intensities to fold change."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import ExperimentPreset
from . import BasePreset, PresetOptions, register_preset, split_target_reference
from .reference import resolve_reference


def _check_reference(refs: np.ndarray, where: str) -> None:
    """A reference band of 0 or less cannot be divided by."""
    bad = np.flatnonzero(refs <= 0)
    if bad.size:
        raise ValueError(
            f"Reference values must be greater than 0, but reference "
            f"{bad[0] + 1} in {where} is {refs[bad[0]]:g}."
        )


@dataclass
class WBOptions(PresetOptions):
    """Options specific to Western Blot analysis."""
    has_reference: bool = False
    reference_protein: str = ""  # for labeled mode: which protein is the reference
    # Paired data (each row one experiment, from 1.8): divide each row by its
    # own control, so the control is 1 in every experiment. Otherwise every
    # row is divided by the mean of the control column.
    each_row: bool = False


def _fold_change(frame: pd.DataFrame, control: str, each_row: bool, what: str = "") -> pd.DataFrame:
    """*frame* divided by its control: row by row, or by the control's mean."""
    of = f" for target '{what}'" if what else ""
    if each_row:
        base = pd.to_numeric(frame[control], errors="coerce").astype(float)
        bad = base[base <= 0]
        if not bad.empty:
            row = int(bad.index[0]) + 1
            raise ValueError(
                f"Control '{control}' is {bad.iloc[0]:g} in row {row}{of}; each row is "
                "divided by its own control, so it must be greater than 0."
            )
        # a row without a control has nothing to be compared with: left out
        return frame.div(base, axis=0)
    control_mean = frame[control].dropna().mean()
    if control_mean == 0:
        raise ValueError(f"Control group mean is zero{of}; cannot normalize.")
    return frame / control_mean


@register_preset(ExperimentPreset.WB)
class WBPreset(BasePreset):

    @property
    def description(self) -> str:
        return "Western Blot fold-change normalization"

    @property
    def default_y_label(self) -> str:
        return "Fold Change"

    def validate_input(self, df: pd.DataFrame, options: PresetOptions) -> None:
        opts = options if isinstance(options, WBOptions) else WBOptions(**vars(options))
        if opts.control_group and opts.control_group not in df.columns:
            raise ValueError(
                f"Control group '{opts.control_group}' not found in data columns: "
                f"{list(df.columns)}"
            )

    def transform(self, df: pd.DataFrame, options: PresetOptions) -> pd.DataFrame:
        opts = options if isinstance(options, WBOptions) else WBOptions(**vars(options))
        self.validate_input(df, opts)

        result = df.copy()

        # Step 1: If reference protein present, compute target/reference ratio
        # Layout: top half rows = target protein, bottom half = reference (e.g. GAPDH)
        if opts.has_reference:
            new_data: dict[str, list[float]] = {}
            for col in result.columns:
                targets, refs = split_target_reference(
                    result[col], len(result), "Reference mode"
                )
                _check_reference(refs, f"'{col}'")
                new_data[col] = list(targets / refs)
            max_len = max(len(v) for v in new_data.values())
            for col in new_data:
                while len(new_data[col]) < max_len:
                    new_data[col].append(np.nan)
            result = pd.DataFrame(new_data)

        # Step 2: fold change over the control (each row's own, or the mean)
        control = opts.control_group or result.columns[0]
        return _fold_change(result, control, opts.each_row)

    def transform_labeled(
        self,
        labels: pd.Series,
        df_numeric: pd.DataFrame,
        options: PresetOptions,
    ) -> list[tuple[str, pd.DataFrame]]:
        """Transform labeled WB data (label column + numeric columns) into
        per-target fold-change DataFrames.

        Parameters
        ----------
        labels : pd.Series
            Protein name for each row (e.g. "Target-A", "GAPDH").
        df_numeric : pd.DataFrame
            Wide-format numeric data (columns = treatment groups).
        options : PresetOptions
            Must include ``control_group`` and optionally ``reference_protein``.

        Returns
        -------
        list of (protein_name, fold_change_df) tuples, one per target protein.
        """
        opts = options if isinstance(options, WBOptions) else WBOptions(**vars(options))

        proteins = list(dict.fromkeys(labels))  # unique, preserving order
        ref_name = resolve_reference(proteins, opts.reference_protein)

        if ref_name not in proteins:
            raise ValueError(
                f"Reference protein '{ref_name}' not found in label column. "
                f"Available proteins: {proteins}"
            )

        targets = [p for p in proteins if p != ref_name]
        if not targets:
            raise ValueError("No target proteins found (all rows are reference).")

        ref_mask = labels.values == ref_name
        ref_rows = df_numeric.loc[ref_mask].reset_index(drop=True)
        for col in ref_rows.columns:
            _check_reference(
                pd.to_numeric(ref_rows[col], errors="coerce").to_numpy(dtype=float),
                f"'{col}' ({ref_name})",
            )

        control = opts.control_group or df_numeric.columns[0]
        if control not in df_numeric.columns:
            raise ValueError(
                f"Control group '{control}' not found in data columns: "
                f"{list(df_numeric.columns)}"
            )

        results: list[tuple[str, pd.DataFrame]] = []
        for target in targets:
            t_mask = labels.values == target
            t_rows = df_numeric.loc[t_mask].reset_index(drop=True)

            n_target = len(t_rows)
            n_ref = len(ref_rows)
            if n_target != n_ref:
                raise ValueError(
                    f"Target '{target}' has {n_target} replicates but reference "
                    f"'{ref_name}' has {n_ref}. They must match."
                )

            # Row-wise ratio: target / reference
            ratio_df = t_rows / ref_rows.values

            # Fold change over the control (each row's own, or the mean)
            results.append((target, _fold_change(ratio_df, control, opts.each_row, target)))

        return results
