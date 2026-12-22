"""Protein loading table from a BCA (or Bradford) assay, from 1.8.

The BCA tool (ribbon: Experiment Presets → More) fits the standards and back-calculates
the sample wells. This module turns those concentrations into what to pipette so that
every sample is loaded at the same protein concentration: sample, loading
buffer, an optional additive (a reducing agent) and diluent.

Labs do this the same way but with their own habits: standards in mg/mL or
µg/mL, the sample diluted before the assay, 5x or 4x buffer, PBS or lysis
buffer as diluent, a final concentration or a mass per lane. Those habits are
a :class:`LoadingProtocol`, which can be saved and shared as a protocol file
(see ``xstars.protocol_file``). The arithmetic is plain numpy and pandas.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
import pandas as pd

from .standard_curve import CurveFitResult, back_calculate, range_marks

# Concentrations in the tables are µg/µL (= mg/mL).
STANDARD_UNITS = {"ug/uL": 1.0, "ug/mL": 1000.0}  # per µg/µL
STANDARD_UNIT_LABELS = {"ug/uL": "µg/µL (mg/mL)", "ug/mL": "µg/mL"}
TARGETS = ("concentration", "mass")
AVERAGES = ("concentration", "od")
FIT_METHODS = ("auto", "four_pl", "three_pl", "linear", "log_linear_reg", "interpolation")


@dataclass
class LoadingProtocol:
    """A lab's way of turning a BCA plate into a loading table.

    Only settings, never data. Every field has a range (see
    :meth:`problems`) so a shared file cannot ask for nonsense volumes.
    """

    # The assay
    standard_unit: str = "ug/uL"  # unit of the standards' column headers
    fit_method: str = "auto"
    average: str = "concentration"  # back-calculate each well, then average
    dilution_factor: float = 5.0  # samples were diluted this much for the assay
    # What each sample becomes
    target: str = "concentration"  # or "mass": µg per lane
    final_concentration: float = 2.0  # µg/µL in the loading mix
    total_volume: float = 100.0  # µL of loading mix per sample
    mass_per_lane: float = 30.0  # µg, target "mass"
    lane_volume: float = 15.0  # µL loaded per lane, target "mass"
    lanes: int = 1  # lanes per sample, target "mass"
    match_lowest: bool = False  # every sample at the most dilute one's best
    # The mix
    buffer_name: str = "Loading buffer"
    buffer_strength: float = 5.0  # 5x
    additive_name: str = ""  # e.g. "DTT" or "β-ME"; empty: none
    additive_strength: float = 10.0  # 10x, used only with a name
    diluent_name: str = "PBS"
    decimals: int = 1  # pipetting volumes

    def problems(self) -> list[str]:
        """What is out of range; empty when the protocol can be used."""
        out: list[str] = []

        def number(name: str, low: float, high: float) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                out.append(f"{name} must be a number")
            elif not math.isfinite(value) or not low <= value <= high:
                out.append(f"{name} must be between {low:g} and {high:g}")

        def choice(name: str, allowed: tuple[str, ...] | dict[str, Any]) -> None:
            value = getattr(self, name)
            if not isinstance(value, str) or value not in allowed:
                out.append(f"{name} must be one of: {', '.join(allowed)}")

        def text(name: str, limit: int = 40) -> None:
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) > limit:
                out.append(f"{name} must be text of at most {limit} characters")

        choice("standard_unit", STANDARD_UNITS)
        choice("fit_method", FIT_METHODS)
        choice("average", AVERAGES)
        choice("target", TARGETS)
        number("dilution_factor", 1, 10000)
        number("final_concentration", 0.001, 100)
        number("total_volume", 1, 10000)
        number("mass_per_lane", 0.01, 1000)
        number("lane_volume", 0.1, 1000)
        number("lanes", 1, 100)
        if isinstance(self.lanes, float) and not self.lanes.is_integer():
            out.append("lanes must be a whole number")
        number("buffer_strength", 1.01, 100)
        number("additive_strength", 1.01, 1000)
        number("decimals", 0, 3)
        if isinstance(self.decimals, float) and not self.decimals.is_integer():
            out.append("decimals must be a whole number")
        if not isinstance(self.match_lowest, bool):
            out.append("match_lowest must be true or false")
        for name in ("buffer_name", "additive_name", "diluent_name"):
            text(name)
        if not out:
            # The reagents name columns of the table: they must not be empty
            # (buffer, diluent), clash with each other or with the fixed ones.
            fixed = {"sample", "total", "protein", "assay", "stock", "note"}
            seen: set[str] = set()
            for name in ("buffer_name", "additive_name", "diluent_name"):
                key = getattr(self, name).strip().casefold()
                if not key:
                    if name != "additive_name":
                        out.append(f"{name} must not be empty")
                    continue
                if key in fixed or key in seen:
                    out.append(f"{name} '{getattr(self, name).strip()}' would repeat a column name")
                seen.add(key)
        if not out and self.target == "mass" and self.mass_per_lane / self.lane_volume > 100:
            out.append("mass_per_lane / lane_volume must be at most 100 µg/µL")
        if not out and self._fixed_fraction() >= 1:
            out.append("loading buffer and additive leave no room for the sample")
        return out

    def check(self) -> LoadingProtocol:
        problems = self.problems()
        if problems:
            raise ValueError("Protocol: " + "; ".join(problems) + ".")
        return self

    # -- derived ------------------------------------------------------------

    def _fixed_fraction(self) -> float:
        fraction = 1 / self.buffer_strength
        if self.additive_name.strip():
            fraction += 1 / self.additive_strength
        return fraction

    def mix_volume(self) -> float:
        """µL of loading mix made for each sample."""
        if self.target == "mass":
            return float(self.lane_volume) * int(self.lanes)
        return float(self.total_volume)

    def concentration(self) -> float:
        """The target concentration in the mix, µg/µL."""
        if self.target == "mass":
            return float(self.mass_per_lane) / float(self.lane_volume)
        return float(self.final_concentration)

    def describe(self) -> str:
        """One line for the results sheet."""
        if self.target == "mass":
            aim = (
                f"{self.mass_per_lane:g} µg in {self.lane_volume:g} µL per lane"
                + (f" × {int(self.lanes)} lanes" if int(self.lanes) > 1 else "")
            )
        else:
            aim = f"{self.final_concentration:g} µg/µL in {self.total_volume:g} µL"
        if self.match_lowest:
            aim = f"all samples at the most dilute one's highest (at most {aim})"
        parts = [
            aim,
            f"{self.buffer_strength:g}× {self.buffer_name}",
        ]
        if self.additive_name.strip():
            parts.append(f"{self.additive_strength:g}× {self.additive_name}")
        parts.append(f"made up with {self.diluent_name}")
        parts.append(f"samples diluted {self.dilution_factor:g}× for the assay")
        return ", ".join(parts)

    def summary(self) -> list[str]:
        """A few short lines for the windows: what is loaded, with what, from what."""
        if self.target == "mass":
            aim = f"{self.mass_per_lane:g} µg per lane in {self.lane_volume:g} µL"
            if int(self.lanes) > 1:
                aim += f", {int(self.lanes)} lanes per sample"
        else:
            aim = f"Each sample: {self.total_volume:g} µL at {self.final_concentration:g} µg/µL"
        if self.match_lowest:
            aim += " or less: all as the most dilute one allows"
        mix = f"{self.buffer_strength:g}× {self.buffer_name}"
        if self.additive_name.strip():
            mix += f", {self.additive_strength:g}× {self.additive_name}"
        wells = (
            "average the wells' OD, then back-calculate" if self.average == "od"
            else "back-calculate each well, then average"
        )
        return [
            aim,
            f"{mix}, {self.diluent_name} to volume",
            f"Samples diluted {self.dilution_factor:g}× for the assay; "
            f"standards in {STANDARD_UNIT_LABELS[self.standard_unit]}",
            f"Replicate wells: {wells}",
        ]

    def to_settings(self) -> dict[str, Any]:
        """The settings as JSON values; whole-number fields as ints, the rest
        of the numbers as floats, so equal settings always write the same
        text (and give the same protocol code)."""
        out = asdict(self)
        for item in fields(self):
            value = out[item.name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if item.name in ("lanes", "decimals"):
                out[item.name] = int(value) if float(value).is_integer() else value
            else:
                out[item.name] = float(value)
        return out

    @classmethod
    def from_settings(cls, settings: dict[str, Any]) -> tuple[LoadingProtocol, list[str]]:
        """A protocol from a settings dict, and the keys it did not know."""
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(settings) - known)
        values = {key: value for key, value in settings.items() if key in known}
        if "lanes" in values and isinstance(values["lanes"], float) and values["lanes"].is_integer():
            values["lanes"] = int(values["lanes"])
        if "decimals" in values and isinstance(values["decimals"], float) and values["decimals"].is_integer():
            values["decimals"] = int(values["decimals"])
        return cls(**values), unknown


@dataclass
class LoadingTable:
    """What to pipette for each sample, and why a sample was left out."""

    rows: pd.DataFrame  # one row per sample
    target: float  # µg/µL in the mix
    volume: float  # µL of mix per sample
    notes: list[str]

    def values(self) -> list[list[Any]]:
        """Header row and rows, for writing into a sheet."""
        frame = self.rows.astype(object).where(self.rows.notna(), None)
        return [list(frame.columns), *frame.values.tolist()]


def _round(value: float, decimals: int) -> float:
    return float(round(value, decimals))


def loading_table(
    fit: CurveFitResult, samples: pd.DataFrame, protocol: LoadingProtocol
) -> LoadingTable:
    """The loading table for *samples* (columns = samples, rows = wells).

    Concentrations come from *fit*, which was fitted on standards in
    ``protocol.standard_unit``. Wells outside the standards are left out; a
    sample with no usable well, or too dilute to reach the target, gets no
    volumes and says why.
    """
    protocol.check()
    scale = STANDARD_UNITS[protocol.standard_unit]  # standard unit per µg/µL
    decimals = int(protocol.decimals)
    volume = protocol.mix_volume()
    buffer = volume / protocol.buffer_strength
    additive = volume / protocol.additive_strength if protocol.additive_name.strip() else 0.0
    room = volume - buffer - additive

    records = []
    for column in samples.columns:
        od = pd.to_numeric(samples[column], errors="coerce").to_numpy(dtype=float)
        od = od[np.isfinite(od)]
        marks = range_marks(fit, od) if od.size else np.array([], dtype=object)
        outside = int(np.sum(marks != "")) if od.size else 0
        if protocol.average == "od":
            usable = od[marks == ""] if od.size else od
            wells = (
                back_calculate(fit, np.array([usable.mean()])) if usable.size else np.array([])
            )
            per_well = back_calculate(fit, od) if od.size else np.array([])
        else:
            per_well = back_calculate(fit, od) if od.size else np.array([])
            wells = per_well[np.isfinite(per_well)]
        per_well = per_well[np.isfinite(per_well)]
        assay = float(np.mean(wells)) / scale if wells.size else math.nan
        cv = (
            float(np.std(per_well, ddof=1) / np.mean(per_well) * 100)
            if per_well.size >= 2 and np.mean(per_well) > 0 else math.nan
        )
        stock = assay * protocol.dilution_factor
        records.append({
            "name": str(column), "wells": int(od.size), "outside": outside,
            "assay": assay, "cv": cv, "stock": stock,
            "best": stock * room / volume if math.isfinite(stock) else math.nan,
        })

    target = protocol.concentration()
    notes: list[str] = []
    if protocol.match_lowest:
        best = [r["best"] for r in records if math.isfinite(r["best"]) and r["best"] > 0]
        if not best:
            raise ValueError("No sample has a concentration inside the standards.")
        # Round down, so the most dilute sample still fits.
        target = min(target, _floor_sig(min(best)))
        if target <= 0:
            raise ValueError("The most dilute sample is too dilute to load.")
        notes.append(f"All samples at {target:g} µg/µL, the highest the most dilute sample allows.")

    unit = "µg/µL"
    columns = [
        "Sample", f"Assay ({unit})", "CV of wells (%)", f"Stock ({unit})",
        "Sample (µL)", f"{protocol.buffer_name} (µL)",
    ]
    if protocol.additive_name.strip():
        columns.append(f"{protocol.additive_name} (µL)")
    columns += [f"{protocol.diluent_name} (µL)", "Total (µL)", "Protein (µg)", "Note"]

    rows = []
    for record in records:
        reasons = []
        if record["outside"]:
            reasons.append(
                f"{record['outside']} of {record['wells']} wells outside the standards"
            )
        sample_ul = buffer_ul = additive_ul = diluent_ul = total_ul = protein = None
        if not math.isfinite(record["stock"]) or record["stock"] <= 0:
            reasons.append("no concentration: dilute less or more and measure again")
        elif target * volume / record["stock"] > room + 10 ** -(decimals + 1):
            reasons.append(
                f"too dilute: at most {_floor_sig(record['best']):g} {unit}"
            )
        else:
            sample_ul = _round(target * volume / record["stock"], decimals)
            buffer_ul = _round(buffer, decimals)
            additive_ul = _round(additive, decimals) if protocol.additive_name.strip() else None
            diluent_ul = _round(volume - sample_ul - buffer_ul - (additive_ul or 0), decimals)
            diluent_ul = max(diluent_ul, 0.0)
            total_ul = _round(sample_ul + buffer_ul + (additive_ul or 0) + diluent_ul, decimals)
            protein = float(round(sample_ul * record["stock"], 2))
        row = [
            record["name"], _finite(record["assay"], 4), _finite(record["cv"], 1),
            _finite(record["stock"], 3), sample_ul, buffer_ul,
        ]
        if protocol.additive_name.strip():
            row.append(additive_ul)
        row += [diluent_ul, total_ul, protein, "; ".join(reasons)]
        rows.append(row)
    frame = pd.DataFrame(rows, columns=columns)
    if frame["Sample (µL)"].isna().any():
        notes.append("Samples without volumes cannot be loaded as set; the Note column says why.")
    return LoadingTable(frame, target, volume, notes)


def _floor_sig(value: float, digits: int = 3) -> float:
    """Round down to *digits* significant figures, ignoring float noise
    (0.39999999 -> 0.4), so a target from it is always reachable."""
    if not math.isfinite(value) or value < 1e-9:
        return 0.0  # nothing measurable to load
    step = 10 ** (math.floor(math.log10(value)) - digits + 1)
    return float(f"{math.floor(round(value / step, 6)) * step:.{digits}g}")


def _finite(value: float, digits: int) -> float | None:
    return float(round(value, digits)) if math.isfinite(value) else None
