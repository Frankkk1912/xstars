"""Read Excel selection and convert between wide / long table formats."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Protocol

import pandas as pd

from .config import PrismConfig


class SelectionPayloadLike(Protocol):
    """Structural type accepted by the host-independent constructor."""

    values: list[list[Any]]


class DataHandler:
    """Read the active Excel selection and prepare data for analysis."""

    def __init__(self, config: PrismConfig | None = None) -> None:
        self.config = config or PrismConfig()
        self.data_sha256 = ""  # fingerprint of the last selection read

    # ------------------------------------------------------------------
    # Excel integration
    # ------------------------------------------------------------------

    def read_selection(self) -> pd.DataFrame:
        """Read the current Excel selection as a wide-format DataFrame.

        Columns = group names (from the first row of the selection).
        Rows = replicate values.
        """
        xw = import_module("xlwings")

        book = xw.Book.caller()
        sel = book.selection
        self._selection_ref = sel  # cache for insertion later

        raw = sel.options(pd.DataFrame, header=1, index=False).value
        return self.clean(raw)

    def read_selection_with_labels(self) -> tuple[pd.Series, pd.DataFrame]:
        """Read the current Excel selection where the first column contains
        string labels (e.g. protein names) and remaining columns are numeric.

        Returns
        -------
        (labels, numeric_df) where labels is a Series of strings and
        numeric_df is a wide-format DataFrame with group columns.
        """
        xw = import_module("xlwings")

        book = xw.Book.caller()
        sel = book.selection
        self._selection_ref = sel

        raw = sel.options(pd.DataFrame, header=1, index=False).value
        raw.columns = [str(c).strip() for c in raw.columns]

        # First column is the label column
        label_col = raw.columns[0]
        labels = raw[label_col].astype(str).str.strip()
        numeric_df = raw.drop(columns=[label_col])

        # Coerce numeric columns
        for col in numeric_df.columns:
            numeric_df[col] = pd.to_numeric(numeric_df[col], errors="coerce")

        # Drop all-NaN rows
        valid = ~numeric_df.isna().all(axis=1)
        labels = labels.loc[valid].reset_index(drop=True)
        numeric_df = numeric_df.loc[valid].reset_index(drop=True)

        return labels, numeric_df

    def read_from_range(self, sheet: Any, address: str) -> pd.DataFrame:
        """Read a specific range (e.g. ``"A1:D10"``) as wide DataFrame."""
        rng = sheet.range(address)
        raw = rng.options(pd.DataFrame, header=1, index=False).value
        self._selection_ref = rng
        return self.clean(raw)

    def get_insertion_cell(self, sheet: Any) -> str:
        """Return the cell address where the chart should be placed.

        Default: *insert_offset_cols* columns to the right of the selection.
        """
        sel = self._selection_ref
        top_row = sel.row
        right_col = sel.column + sel.columns.count + self.config.insert_offset_cols
        # Pass a single (row, col) tuple: the two-argument form raises
        # ValueError("Invalid parameters") on the macOS xlwings implementation.
        return sheet.range((top_row, right_col)).address

    # ------------------------------------------------------------------
    # Host-independent construction
    # ------------------------------------------------------------------

    @classmethod
    def from_values(cls, values: list[list[object]]) -> pd.DataFrame:
        """Build a clean wide DataFrame from a rectangular 2D value matrix.

        The first row contains column headers, matching Excel/WPS Selection
        serialization. Contract validation is intentionally performed before
        this method at host boundaries; this constructor remains usable by the
        in-process Excel adapter and unit tests.
        """
        if not values or not values[0]:
            raise ValueError("Selection values must include a header row.")
        width = len(values[0])
        if any(len(row) != width for row in values):
            raise ValueError("Selection values must be rectangular.")
        headers = [str(value).strip() for value in values[0]]
        raw = pd.DataFrame(values[1:], columns=pd.Index(headers, dtype=object))
        return cls.clean(raw)

    @classmethod
    def from_selection_payload(cls, payload: SelectionPayloadLike) -> pd.DataFrame:
        """Build a clean DataFrame from a validated SelectionPayload DTO."""
        return cls.from_values(payload.values)

    # ------------------------------------------------------------------
    # Data cleaning & transformation
    # ------------------------------------------------------------------

    @staticmethod
    def clean(df: pd.DataFrame) -> pd.DataFrame:
        """Drop all-NaN rows and coerce non-numeric values to NaN."""
        # Ensure column names are strings
        df.columns = [str(c).strip() for c in df.columns]
        # Coerce each column to numeric
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        # Drop rows where every value is NaN
        df = df.dropna(how="all").reset_index(drop=True)
        return df

    @staticmethod
    def wide_to_long(df: pd.DataFrame) -> pd.DataFrame:
        """Convert wide DataFrame (cols=groups) to long format with
        columns ``['Group', 'Value']``, dropping NaN values.
        """
        long = df.melt(var_name="Group", value_name="Value")
        long = long.dropna(subset=["Value"]).reset_index(drop=True)
        return long

    @staticmethod
    def group_names(df: pd.DataFrame) -> list[str]:
        """Return the list of group (column) names from a wide DataFrame."""
        return list(df.columns)

    @staticmethod
    def group_sizes(df: pd.DataFrame) -> dict[str, int]:
        """Return {group_name: n_valid_values} for a wide DataFrame."""
        # dropna().shape[0] is already a Python int; the redundant int() call
        # tripped the lint gate without adding value.
        return {col: df[col].dropna().shape[0] for col in df.columns}

    @staticmethod
    def validate(
        df: pd.DataFrame,
        min_groups: int = 2,
        min_n: int = 3,
        *,
        min_n_by_column: dict[str, int] | None = None,
    ) -> None:
        """Raise ``ValueError`` if data does not meet minimum requirements.

        *min_n_by_column* overrides *min_n* for named columns, used when a
        CCK-8 or LDH Blank / background column may have a single value.
        """
        n_groups = len(df.columns)
        if n_groups < min_groups:
            raise ValueError(f"Need at least {min_groups} groups, got {n_groups}.")
        overrides = min_n_by_column or {}
        for col in df.columns:
            n = df[col].dropna().shape[0]
            needed = overrides.get(str(col), min_n)
            if n < needed:
                raise ValueError(
                    f"Group '{col}' has only {n} valid values (minimum {needed}). "
                    "Optional next steps: add independent replicates; if these "
                    "rows are technical repeats, average them by biological "
                    "replicate first; if this is a Blank or background column, "
                    "check that the CCK-8 or LDH preset recognised it. "
                    "XSTARS does not rewrite the table."
                )
