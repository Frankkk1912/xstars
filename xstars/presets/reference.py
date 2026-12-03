"""Recognise the loading control / reference gene among row labels."""

from __future__ import annotations

import re
from collections.abc import Sequence

# Names compared after lower-casing, dropping anything in brackets, and
# removing spaces and - _ . / +. Greek letters are spelled out.
_PROTEINS = {
    "gapdh", "actb", "actin", "betaactin", "bactin", "tubulin", "alphatubulin",
    "atubulin", "betatubulin", "btubulin", "tuba", "tuba1a", "tubb", "vinculin",
    "vcl", "histoneh3", "h3", "totalh3", "laminb1", "lmnb1", "coxiv", "cox4",
    "tbp", "ponceau", "ponceaus", "totalprotein", "stainfree",
}
_GENES = {
    "18s", "18srrna", "rn18s", "rn18s1", "u6", "u6snrna", "rnu6", "rnu6b",
    "rnu61", "b2m", "hprt", "hprt1", "rplp0", "36b4", "ppia", "cyclophilina",
    "ywhaz", "rpl13a", "ubc", "gusb", "hmbs", "sdha", "tfrc", "pgk1",
    "eef1a1", "5s", "rnu44", "rnu48", "snord44", "snord48", "celmir39",
}
_REFERENCES = _PROTEINS | _GENES
_BRACKETS = re.compile(r"[(（\[].*?[)）\]]")
_STRIP = re.compile(r"[\s\-_./+]+")


def _key(name: object) -> str:
    text = _BRACKETS.sub("", str(name)).lower()
    text = text.replace("β", "beta").replace("α", "alpha")
    return _STRIP.sub("", text)


def is_reference_name(name: object) -> bool:
    """Whether *name* reads as a loading control or reference gene."""
    return _key(name) in _REFERENCES


def find_reference(names: Sequence[str]) -> str:
    """The reference among *names*: a recognised name, else the last one.

    With several recognised names (say GAPDH and β-actin) the last of them is
    used, matching the old rule that the reference comes last.
    """
    matches = [name for name in names if is_reference_name(name)]
    return matches[-1] if matches else names[-1]


def resolve_reference(names: Sequence[str], chosen: str) -> str:
    """The reference to use: the one the user chose, else :func:`find_reference`."""
    return chosen or find_reference(names)
