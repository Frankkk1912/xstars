"""Read dose concentrations from column headers such as ``10 µM`` or ``1e-3``."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal

MIN_DOSES = 3

# canonical unit -> (dimension, factor to the base unit of that dimension)
_UNITS: dict[str, tuple[str, Decimal]] = {
    "M": ("molar", Decimal("1")),
    "mM": ("molar", Decimal("1e-3")),
    "µM": ("molar", Decimal("1e-6")),
    "nM": ("molar", Decimal("1e-9")),
    "pM": ("molar", Decimal("1e-12")),
    "fM": ("molar", Decimal("1e-15")),
    "mg/mL": ("mass", Decimal("1e-3")),
    "µg/mL": ("mass", Decimal("1e-6")),
    "ng/mL": ("mass", Decimal("1e-9")),
    "pg/mL": ("mass", Decimal("1e-12")),
    "g/L": ("mass", Decimal("1e-3")),
    "mg/L": ("mass", Decimal("1e-6")),
    "µg/L": ("mass", Decimal("1e-9")),
    "ng/L": ("mass", Decimal("1e-12")),
    "U/mL": ("activity", Decimal("1")),
    "IU/mL": ("international units", Decimal("1")),
    "%": ("percent", Decimal("1")),
}

# Spellings are compared in lower case with the micro sign written as "u".
_ALIASES: dict[str, str] = {
    unit.lower().replace("µ", "u"): unit for unit in _UNITS if unit != "M"
}
_ALIASES.update(
    {
        "mol/l": "M",
        "mmol/l": "mM",
        "umol/l": "µM",
        "nmol/l": "nM",
        "pmol/l": "pM",
        "fmol/l": "fM",
    }
)

_HEADER = re.compile(
    r"""^(?:(?P<prefix>.*?[^\W\d_].*?)[\s_:]+)?  # optional compound name + separator
    (?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?
               |\.\d+(?:[eE][+-]?\d+)?)
    \s*\(?\s*(?P<unit>[A-Za-z%µ]+(?:/[A-Za-z]+)?)?\s*\)?$""",
    re.VERBOSE,
)


@dataclass(frozen=True)
class DoseHeaders:
    """Concentrations recognised in a table's headers."""

    columns: list[str]
    concentrations: list[float]
    unit: str = ""
    # Columns that are not doses (zero dose, DMSO, …) and stay out of the fit.
    skipped: list[str] = field(default_factory=list)

    def summary(self) -> str:
        values = ", ".join(f"{value:g}" for value in self.concentrations)
        return f"{values} {self.unit}".strip()


def _canonical_unit(text: str) -> str | None:
    if text == "M":
        return "M"
    return _ALIASES.get(text.lower().replace("µ", "u"))


def _parse_header(header: str) -> tuple[str, Decimal, str] | None:
    """Return (drug name, value, unit), or None when it is not a concentration."""
    # NFKC folds full-width characters and turns U+00B5 into Greek mu.
    text = unicodedata.normalize("NFKC", header).replace("μ", "µ").strip()
    match = _HEADER.match(text)
    if match is None:
        return None
    unit = ""
    if match["unit"]:
        found = _canonical_unit(match["unit"])
        if found is None:
            return None
        unit = found
    prefix = (match["prefix"] or "").strip(" _:")
    # "Dose_1" or "Day 3" is a label; a name needs a unit to count as a dose.
    if prefix and not unit:
        return None
    return prefix, Decimal(match["number"].replace(",", "")), unit


def parse_dose_headers(
    columns: Sequence[str], *, exclude: Sequence[str] = ()
) -> DoseHeaders:
    """Read doses from *columns*, leaving out *exclude* (control and blank).

    Raises ``ValueError`` with a user-facing reason when the headers do not
    describe one unambiguous dose series. Nothing is guessed: a header that
    contains a digit but is not a concentration is an error, while one without
    digits (``DMSO``) is listed in ``skipped``.
    """
    doses: list[tuple[str, str, Decimal, str]] = []
    skipped: list[str] = []
    for column in columns:
        if column in exclude:
            continue
        parsed = _parse_header(column)
        if parsed is None:
            if any(char.isdigit() for char in column):
                raise ValueError(
                    f"Header '{column}' is not a concentration. "
                    "Use headers such as 0.1 µM, 10 µM or 100."
                )
            skipped.append(column)
            continue
        name, value, unit = parsed
        if value == 0:
            skipped.append(column)
            continue
        doses.append((column, name, value, unit))

    if len(doses) < MIN_DOSES:
        raise ValueError(
            f"Found {len(doses)} concentration(s) in the headers; "
            f"at least {MIN_DOSES} above zero are needed."
        )

    names = {name.casefold() for _, name, _, _ in doses}
    if len(names) > 1:
        raise ValueError(
            "The headers name more than one compound. Select one compound at a time."
        )
    units = [unit for _, _, _, unit in doses]
    if "" in units and any(units):
        raise ValueError("Some headers have a unit and some do not.")
    if len({_UNITS[unit][0] for unit in units if unit}) > 1:
        raise ValueError(
            "The headers mix units that cannot be converted: "
            + ", ".join(dict.fromkeys(units))
            + "."
        )

    # Most common unit; ties go to the one that appears first.
    target = Counter(units).most_common(1)[0][0]
    concentrations = [
        float(value * _UNITS[unit][1] / _UNITS[target][1]) if unit else float(value)
        for _, _, value, unit in doses
    ]
    if len(set(concentrations)) != len(concentrations):
        raise ValueError("Two headers give the same concentration.")
    return DoseHeaders(
        columns=[column for column, *_ in doses],
        concentrations=concentrations,
        unit=target,
        skipped=skipped,
    )
