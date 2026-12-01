"""Viability / inhibition preset (CCK-8, MTT, CellTiter-Glo and similar).

Wells are normalised between a 100 % reference (control) and a 0 % reference
(blank), and reported as viability or inhibition. The dose-response fit always
runs on the viability scale, so both readouts give the same IC50.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

from ..config import MIN_BOX_WELLS, DoseFigure, ExperimentPreset, ViabilityReadout
from ..tools.concentration import DoseHeaders, parse_dose_headers
from ..tools.standard_curve import four_param_logistic as _four_param_logistic  # noqa: F401
from . import BasePreset, PresetOptions, register_preset

IC50_LEVEL = 50.0
_MIN_AUTO_R_SQUARED = 0.8


@dataclass
class CCK8Options(PresetOptions):
    """Options specific to viability / inhibition assays."""

    blank_group: str = ""
    readout: ViabilityReadout = ViabilityReadout.VIABILITY
    figure: DoseFigure = DoseFigure.GROUPS
    fit_ic50: bool = False
    fit_method: str = "auto"  # "auto", "three_pl", "log_linear"
    dose_box: bool = False
    # Explicit doses for callers without a dialog. Empty = read the headers.
    concentrations: list[float] = field(default_factory=list)


@dataclass
class CCK8FitInfo:
    """Lightweight data passed to PlotEngine for dose-response visualization.

    The defaults describe figures saved before 1.4, which must still redraw.
    """

    concentrations: list[float]
    fit_params: dict
    dose_col_names: list[str]
    unit: str = ""
    readout: str = "viability"
    show_ic50: bool = True
    ic50_text: str = ""
    # 1 = wells and means drawn alike; kept so saved figures rebuild unchanged.
    style: int = 1


@dataclass
class CCK8Result:
    """Transformed values plus the dose-response fit, when one was requested."""

    viability_df: pd.DataFrame
    doses: DoseHeaders | None = None
    ic50: float | None = None
    # (">", 100.0) when the curve never reaches 50 % within the tested doses.
    ic50_bound: tuple[str, float] | None = None
    ic50_95ci: tuple[float, float] | None = None
    r_squared: float | None = None
    fit_params: dict | None = None

    @property
    def ic50_text(self) -> str:
        """IC50 without its unit, e.g. ``4.613`` or ``>100``; empty if unknown."""
        if self.ic50 is not None:
            return f"{self.ic50:.4g}"
        if self.ic50_bound is not None:
            return f"{self.ic50_bound[0]}{self.ic50_bound[1]:g}"
        return ""


def _three_param_logistic(x, bottom, ic50, hill):
    """3-parameter logistic (3PL) dose-response curve (top fixed at 100).

    ``ic50`` here is the curve's midpoint between *bottom* and 100, which is
    only the 50 % concentration when *bottom* is 0.
    """
    return bottom + (100.0 - bottom) / (1.0 + (x / ic50) ** hill)


def _log_linear_ic50(means, concentrations):
    """Find IC50 by linear interpolation in log(concentration) space.

    Looks for where viability crosses 50% between adjacent concentration points.
    Returns IC50 value or None if no crossing found.
    """
    order = np.argsort(np.asarray(concentrations, dtype=float))
    log_conc = np.log10(np.asarray(concentrations, dtype=float)[order])
    means = np.asarray(means, dtype=float)[order]

    for i in range(len(means) - 1):
        y1, y2 = means[i], means[i + 1]
        # Check if 50% crossing exists between these two points
        if (y1 - IC50_LEVEL) * (y2 - IC50_LEVEL) <= 0 and y1 != y2:
            # Linear interpolation in log space
            frac = (IC50_LEVEL - y1) / (y2 - y1)
            log_ic50 = log_conc[i] + frac * (log_conc[i + 1] - log_conc[i])
            return 10 ** log_ic50

    return None


def _bound(first: float, last: float, conc: np.ndarray) -> tuple[str, float] | None:
    """Which side of the tested doses the 50 % level lies on."""
    if first > IC50_LEVEL and last > IC50_LEVEL:
        return (">", float(conc.max()))
    if first < IC50_LEVEL and last < IC50_LEVEL:
        return ("<", float(conc.min()))
    return None


def _log_fit(log_x, bottom, log_mid, hill):
    """The 3PL curve written in log10(concentration)."""
    with np.errstate(over="ignore"):  # a steep curve simply reaches *bottom*
        return bottom + (100.0 - bottom) / (1.0 + 10.0 ** ((log_x - log_mid) * hill))


def _log_ic50(bottom: float, log_mid: float, hill: float) -> float:
    """log10 of the concentration where the 3PL curve equals 50 %."""
    return log_mid + np.log10(IC50_LEVEL / (IC50_LEVEL - bottom)) / hill


@register_preset(ExperimentPreset.CCK8)
class CCK8Preset(BasePreset):

    def __init__(self):
        self.last_result: CCK8Result | None = None
        self._readout = ViabilityReadout.VIABILITY

    @property
    def description(self) -> str:
        return "Viability / inhibition assay with optional dose-response curve and IC50"

    @property
    def default_y_label(self) -> str:
        if self._readout is ViabilityReadout.INHIBITION:
            return "Inhibition (%)"
        return "Viability (%)"

    @staticmethod
    def _options(options: PresetOptions) -> CCK8Options:
        return options if isinstance(options, CCK8Options) else CCK8Options(**vars(options))

    def validate_input(self, df: pd.DataFrame, options: PresetOptions) -> None:
        opts = self._options(options)
        if opts.control_group and opts.control_group not in df.columns:
            raise ValueError(
                f"Control group '{opts.control_group}' not found in data columns: "
                f"{list(df.columns)}"
            )
        if opts.blank_group and opts.blank_group not in df.columns:
            raise ValueError(
                f"Blank group '{opts.blank_group}' not found in data columns: "
                f"{list(df.columns)}"
            )

    @staticmethod
    def _doses(df: pd.DataFrame, opts: CCK8Options, control: str) -> DoseHeaders:
        """Doses from explicit values if given, otherwise from the headers."""
        exclude = [control, opts.blank_group]
        if not opts.concentrations:
            return parse_dose_headers(list(df.columns), exclude=exclude)
        columns = [c for c in df.columns if c not in exclude]
        if len(opts.concentrations) != len(columns):
            raise ValueError(
                f"Number of concentrations ({len(opts.concentrations)}) "
                f"does not match number of dose columns ({len(columns)}): "
                f"{columns}"
            )
        if any(value <= 0 for value in opts.concentrations):
            raise ValueError("Concentrations must be greater than zero.")
        return DoseHeaders(columns, [float(value) for value in opts.concentrations])

    def transform(self, df: pd.DataFrame, options: PresetOptions) -> pd.DataFrame:
        opts = self._options(options)
        self.last_result = None
        self._readout = opts.readout
        self.validate_input(df, opts)

        control = opts.control_group or df.columns[0]

        # Blank subtraction
        if opts.blank_group:
            blank_mean = df[opts.blank_group].dropna().mean()
        else:
            blank_mean = 0.0

        control_mean = df[control].dropna().mean() - blank_mean
        if control_mean == 0:
            raise ValueError("Control - Blank OD is zero; cannot compute viability.")

        # Compute viability for all columns except blank
        # Control is kept (viability ≈ 100%) as the reference bar
        exclude = {opts.blank_group} if opts.blank_group else set()
        keep_cols = [c for c in df.columns if c not in exclude]

        viability_data: dict[str, pd.Series] = {}
        for col in keep_cols:
            viability_data[col] = (df[col] - blank_mean) / control_mean * 100.0

        viability_df = pd.DataFrame(viability_data)
        output = (
            100.0 - viability_df
            if opts.readout is ViabilityReadout.INHIBITION
            else viability_df
        )
        self.last_result = CCK8Result(viability_df=output)

        if opts.fit_ic50 or opts.figure.shows_curve:
            doses = self._doses(df, opts, control)
            self.last_result.doses = doses
            if opts.dose_box and opts.figure.shows_curve:
                smallest = int(viability_df[doses.columns].count().min())
                if smallest < MIN_BOX_WELLS:
                    raise ValueError(
                        f"A box plot needs at least {MIN_BOX_WELLS} wells per dose; "
                        f"the smallest dose has {smallest}."
                    )
            self._fit(viability_df[doses.columns], doses.concentrations, opts.fit_method)

        return output

    def _fit(
        self,
        viability_df: pd.DataFrame,
        concentrations: list[float],
        method: str = "auto",
    ) -> None:
        """Fit the curve using the specified method (auto, three_pl, log_linear)."""
        conc = np.array(concentrations, dtype=float)
        assert self.last_result is not None

        if method == "log_linear":
            self._fit_log_linear(viability_df, conc)
            return

        fitted = self._fit_three_pl(viability_df, conc)
        if method == "three_pl":
            if not fitted:
                raise ValueError(
                    "The 3PL curve could not be fitted to these data. "
                    "Choose Auto or Log-linear as the fit method."
                )
            return

        # auto: keep 3PL when it describes the data, otherwise interpolate
        r_squared = self.last_result.r_squared
        if not fitted or r_squared is None or r_squared < _MIN_AUTO_R_SQUARED:
            self._fit_log_linear(viability_df, conc)

    def _fit_three_pl(self, viability_df: pd.DataFrame, conc: np.ndarray) -> bool:
        """Fit 3PL curve (top=100) to every well. Returns True if fit succeeded."""
        long = viability_df.set_axis(np.log10(conc), axis=1).melt().dropna()
        log_x = long["variable"].to_numpy(dtype=float)
        y = long["value"].to_numpy(dtype=float)

        try:
            popt, pcov = curve_fit(
                _log_fit, log_x, y,
                p0=[0.0, float(np.median(np.log10(conc))), 1.0], maxfev=10000,
            )
        except (RuntimeError, ValueError, TypeError):
            return False
        bottom, log_mid, hill = (float(value) for value in popt)
        if not np.all(np.isfinite(popt)) or hill == 0 or abs(log_mid) > 300:
            return False

        # R² describes the curve through the dose means, as it always has.
        means = viability_df.mean().to_numpy()
        predicted = _log_fit(np.log10(conc), *popt)
        ss_res = np.sum((means - predicted) ** 2)
        ss_tot = np.sum((means - np.mean(means)) ** 2)

        assert self.last_result is not None
        result = self.last_result
        result.r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else None

        # The curve is monotonic, so its ends show whether it crosses 50 %.
        first = float(_log_fit(np.log10(conc.min()), *popt))
        last = float(_log_fit(np.log10(conc.max()), *popt))
        result.ic50_bound = _bound(first, last, conc)
        result.ic50 = result.ic50_95ci = None
        if result.ic50_bound is None:
            log_ic50 = _log_ic50(bottom, log_mid, hill)
            result.ic50 = float(10.0**log_ic50)
            result.ic50_95ci = self._log_scale_ci(popt, pcov, log_ic50, len(y))
        result.fit_params = {
            "method": "three_pl",
            "bottom": bottom,
            "top": 100.0,
            "midpoint": float(10.0**log_mid),
            "ic50": result.ic50,
            "hill": hill,
        }
        return True

    @staticmethod
    def _log_scale_ci(
        popt: np.ndarray, pcov: np.ndarray, log_ic50: float, n: int
    ) -> tuple[float, float] | None:
        """95% CI of the IC50, built on log10(IC50) so it stays positive."""
        dof = n - len(popt)
        if dof < 1 or not np.all(np.isfinite(pcov)):
            return None
        bottom, _, hill = popt
        ln10 = np.log(10.0)
        gradient = np.array([
            1.0 / ((IC50_LEVEL - bottom) * ln10 * hill),
            1.0,
            -np.log10(IC50_LEVEL / (IC50_LEVEL - bottom)) / hill**2,
        ])
        half = stats.t.ppf(0.975, dof) * np.sqrt(gradient @ pcov @ gradient)
        if not np.isfinite(half) or half > 100:
            return None
        return (float(10.0 ** (log_ic50 - half)), float(10.0 ** (log_ic50 + half)))

    def _fit_log_linear(self, viability_df: pd.DataFrame, conc: np.ndarray) -> None:
        """Connect the dose means and find IC50 by log-linear interpolation."""
        means = viability_df.mean().to_numpy()
        ic50 = _log_linear_ic50(means, conc)

        assert self.last_result is not None
        result = self.last_result
        result.ic50 = float(ic50) if ic50 is not None else None
        result.ic50_bound = (
            None if ic50 is not None else _bound(means.min(), means.max(), conc)
        )
        result.ic50_95ci = None
        result.r_squared = None
        result.fit_params = {
            "method": "log_linear",
            "ic50": result.ic50,
            "top": 100.0,
        }
