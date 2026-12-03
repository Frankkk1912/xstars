"""Recognise the control group from column names."""

from __future__ import annotations

import re
from collections.abc import Iterable

# Names compared after lower-casing and removing spaces and - _ . ( )
_EXACT = frozenset({
    "control", "controls", "ctrl", "ctl", "con", "cont", "nc",
    "negativecontrol", "vehicle", "veh", "mock", "dmso", "pbs", "saline",
    "untreated", "sham", "scramble", "scrambled", "scr", "vector",
    "emptyvector", "ev",
    "对照", "对照组", "阴性对照", "阴性对照组", "溶剂对照", "溶剂对照组",
    "假手术", "假手术组",
})
# siNC, shCtrl, miR-NC, Ad-GFP, LV-Vector, OE-NC, ...
_PREFIXED = re.compile(
    r"(si|sh|mir|mi|ad|lv|oe|aav)(nc|ctrl|control|con|scr|scramble|scrambled"
    r"|vector|vec|ev|gfp)"
)
_STRIP = re.compile(r"[\s\-_.()（）]+")


def is_control_name(name: object) -> bool:
    """Whether *name* reads as a control group, e.g. Control, siNC, 对照组."""
    key = _STRIP.sub("", str(name)).lower()
    if key.endswith("group") and len(key) > len("group"):
        key = key[: -len("group")]
    return key in _EXACT or _PREFIXED.fullmatch(key) is not None


def find_control_group(names: Iterable[object]) -> str | None:
    """Return the one group named as a control, or None.

    Two or more control-like names (say Control and DMSO) are ambiguous,
    so none is returned and the caller compares all pairs.
    """
    matches = [str(name) for name in names if is_control_name(name)]
    return matches[0] if len(matches) == 1 else None
