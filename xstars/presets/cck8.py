"""Viability / inhibition preset (CCK-8, MTT, CellTiter-Glo and similar).

Wells are normalised between a 100 % reference (control) and a 0 % reference
(blank), and reported as viability or inhibition. The dose-response fit always
runs on the viability scale, so both readouts give the same IC50.

The IC50 is the dose where the curve crosses 50 % viability (GraphPad Prism's
"absolute IC50"). The curve's midpoint between its plateaus, Prism's usual
("relative") IC50, is reported beside it. Both have the profile-likelihood
95 % confidence interval, Prism's default.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import OptimizeWarning, brentq, curve_fit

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
    # An end is None when the data do not determine it.
    ic50_95ci: tuple[float | None, float | None] | None = None
    # The 3PL curve's midpoint between bottom and 100 % (Prism's relative IC50)
    midpoint: float | None = None
    midpoint_95ci: tuple[float | None, float | None] | None = None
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


def _absolute_fit(log_x, bottom, log_ic50, hill):
    """The 3PL curve with log10(IC50), its 50 % crossing, as a parameter."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_mid = log_ic50 - np.log10(IC50_LEVEL / (IC50_LEVEL - bottom)) / hill
    return _log_fit(log_x, bottom, log_mid, hill)


# Least squares run to the precision of the arithmetic, so that the interval
# ends do not depend on where an optimiser chose to stop.
_TIGHT = {"ftol": 1e-15, "xtol": 1e-15, "gtol": 1e-15, "maxfev": 100000}
# A parameter on a log10 scale whose interval runs this far is unbounded.
_PROFILE_LIMIT = 30.0
# Distance (log10 units) from a profile end at which the profile is checked
_NEAR = 1e-8


def _sum_of_squares(model, log_x, y, params) -> float:
    residuals = y - model(log_x, *params)
    return float(residuals @ residuals) if np.all(np.isfinite(residuals)) else np.inf


def _profile_ci(model, log_x, y, popt, index: int, se: float) -> tuple[float | None, float | None] | None:
    """95 % profile-likelihood interval of parameter *index*.

    The interval holds the values for which the best fit with that value
    held fixed has a sum of squares below SS * (1 + F(0.95; 1, df) / df),
    as in GraphPad Prism. An end is None when the data do not determine it:
    the profile never reaches the threshold, or only jumps over it (a steep
    curve whose Hill slope runs off towards a step between two doses), as
    Prism reports such an end as undefined. None when neither end is found.
    """
    dof = len(y) - len(popt)
    best = _sum_of_squares(model, log_x, y, popt)
    if dof < 1 or not np.isfinite(best):
        return None
    limit = best * (1.0 + stats.f.ppf(0.95, 1, dof) / dof)
    free = [i for i in range(len(popt)) if i != index]

    def excess(value: float) -> float:
        def fixed(x, *rest):
            params = list(rest)
            params.insert(index, value)
            return model(x, *params)

        try:
            # A steep curve may run off towards a step (no covariance): only
            # the sum of squares is needed here.
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                rest, _ = curve_fit(fixed, log_x, y, p0=popt[free], **_TIGHT)
        except (RuntimeError, ValueError, TypeError):
            return np.inf
        return _sum_of_squares(fixed, log_x, y, rest) - limit

    def end(side: float) -> float | None:
        inside, step = centre, start
        while excess(centre + side * step) < 0:
            inside = centre + side * step
            step *= 2.0
            if step > _PROFILE_LIMIT:
                return None  # the profile stays below the threshold
        outside = centre + side * step
        if not np.isfinite(excess(outside)):
            return None  # the curve cannot be evaluated there
        root = brentq(excess, inside, outside, xtol=1e-12)
        # A crossing is continuous: just either side of it the profile is
        # at the threshold. A jump over it is not an end the data determine.
        near = max(abs(excess(root - _NEAR)), abs(excess(root + _NEAR)))
        return float(root) if near <= 1e-3 * (limit - best) else None

    centre = float(popt[index])
    start = se if np.isfinite(se) and se > 0 else 0.1
    ends = (end(-1.0), end(1.0))
    return None if ends == (None, None) else ends



def _power_of_ten(
    interval: tuple[float | None, float | None] | None,
) -> tuple[float | None, float | None] | None:
    """An interval on log10(concentration) as concentrations."""
    if interval is None:
        return None
    return tuple(None if end is None else float(10.0**end) for end in interval)  # type: ignore[return-value]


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
        if not np.all(np.isfinite(popt)) or popt[2] == 0 or abs(popt[1]) > 300:
            return False
        try:  # run on to the minimum itself, where GraphPad Prism ends too
            popt, pcov = curve_fit(_log_fit, log_x, y, p0=popt, **_TIGHT)
        except (RuntimeError, ValueError, TypeError):
            pass
        bottom, log_mid, hill = (float(value) for value in popt)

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
            absolute = np.array([bottom, log_ic50, hill])
            result.ic50_95ci = _power_of_ten(_profile_ci(
                _absolute_fit, log_x, y, absolute, 1,
                self._log_ic50_se(popt, pcov),
            ))
        result.midpoint = float(10.0**log_mid)
        result.midpoint_95ci = _power_of_ten(_profile_ci(
            _log_fit, log_x, y, popt, 1, float(np.sqrt(pcov[1, 1]))
        ))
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
    def _log_ic50_se(popt: np.ndarray, pcov: np.ndarray) -> float:
        """Standard error of log10(IC50); it sets the first step of the search."""
        bottom, _, hill = popt
        ln10 = np.log(10.0)
        gradient = np.array([
            1.0 / ((IC50_LEVEL - bottom) * ln10 * hill),
            1.0,
            -np.log10(IC50_LEVEL / (IC50_LEVEL - bottom)) / hill**2,
        ])
        with np.errstate(all="ignore"):
            return float(np.sqrt(gradient @ pcov @ gradient))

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
        result.midpoint = result.midpoint_95ci = None
        result.r_squared = None
        result.fit_params = {
            "method": "log_linear",
            "ic50": result.ic50,
            "top": 100.0,
        }
