"""Style file format, DRAFT (internal from 1.7; not a public promise).

A style file holds how figures look, never what is analyzed: XLUMEN can
draw its built-in charts like Excel's, and XSTARS 2.0 will offer import and
export in the settings window. Until both sides have used it for a while
the format may change without notice; nothing outside this repository and
XLUMEN should read or write it.

Format (JSON)::

    {
      "format": "xstars-style",
      "version": "0-draft",
      "look_version": "1.6",
      "figure": {"figure_style": "tint", "frame": false, ...},
      "colors": {"journal_palette": "xstars", "palette": ["#8c8c8c", ...]}
    }

Unknown keys are ignored when reading, so a newer file still opens. Values
that are not valid for this XSTARS fall back to the current setting.
Notes: ``docs/contract/style-file-draft.md``.
"""

from __future__ import annotations

import json
import re
from dataclasses import fields, replace
from enum import Enum
from typing import Any

from .config import LookVersion, PrismConfig

FORMAT = "xstars-style"
VERSION = "0-draft"

# PrismConfig fields a style carries, by section. Statistics, presets and
# labels belong to the data and are never part of a style.
FIGURE_FIELDS = (
    "chart_type",
    "error_bar",
    "figure_style",
    "frame",
    "figure_size",
    "canvas_mode",
    "bar_width",
    "y_axis_scale",
    "fig_width",
    "fig_height",
    "show_ns",
    "bracket_feet",
    "annotation_format",
)
COLOR_FIELDS = ("journal_palette", "palette")

_COLOR_RE = re.compile(r"#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?")


def _plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, list):
        return list(value)
    return value


def style_from_config(config: PrismConfig) -> dict[str, Any]:
    """The style part of *config* as a style document."""
    return {
        "format": FORMAT,
        "version": VERSION,
        "look_version": config.look_version.value,
        "figure": {name: _plain(getattr(config, name)) for name in FIGURE_FIELDS},
        "colors": {name: _plain(getattr(config, name)) for name in COLOR_FIELDS},
    }


def _coerce(name: str, value: Any, current: Any) -> Any:
    """*value* as the type of field *name*; raises ValueError if it cannot be."""
    if isinstance(current, Enum):
        return type(current)(value)
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise ValueError(name)
        return value
    if isinstance(current, float):
        number = float(value)
        if not 0.5 <= number <= 30:  # inches
            raise ValueError(name)
        return number
    if name == "palette":
        colors = [str(color) for color in value]
        if not colors or not all(_COLOR_RE.fullmatch(color) for color in colors):
            raise ValueError(name)
        return colors
    raise ValueError(name)


def apply_style(document: Any, config: PrismConfig) -> tuple[PrismConfig, list[str]]:
    """A copy of *config* with the document's style; also the keys skipped.

    Raises ``ValueError`` when *document* is not a style file at all.
    """
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise ValueError("Not an XSTARS style file.")
    known = {item.name for item in fields(PrismConfig)}
    changes: dict[str, Any] = {}
    skipped: list[str] = []
    for section, names in (("figure", FIGURE_FIELDS), ("colors", COLOR_FIELDS)):
        values = document.get(section)
        if not isinstance(values, dict):
            continue
        for name, value in values.items():
            if name not in names or name not in known:
                skipped.append(f"{section}.{name}")
                continue
            try:
                changes[name] = _coerce(name, value, getattr(config, name))
            except (TypeError, ValueError):
                skipped.append(f"{section}.{name}")
    try:
        changes["look_version"] = LookVersion(document.get("look_version", config.look_version.value))
    except ValueError:
        skipped.append("look_version")
    return replace(config, **changes), skipped


def dumps(config: PrismConfig) -> str:
    return json.dumps(style_from_config(config), indent=2, ensure_ascii=False) + "\n"


def loads(text: str, config: PrismConfig) -> tuple[PrismConfig, list[str]]:
    try:
        document = json.loads(text)
    except ValueError as exc:
        raise ValueError("Not an XSTARS style file.") from exc
    return apply_style(document, config)
