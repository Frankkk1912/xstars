"""Protocol files: a lab's settings for one kind of experiment, shared as a file.

From 1.8. A protocol file holds settings only, never data or code, so it
can be sent around and published in a community library. The first kind is
``bca-loading`` (:class:`xstars.tools.protein_loading.LoadingProtocol`);
other experiments can follow with a ``kind`` of their own. How figures look
is never part of a protocol. The format is public:
``docs/contract/protocol-file.md``.

The core is plain JSON handling: no Tk, no Excel.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tools.protein_loading import LoadingProtocol

FORMAT = "xstars-protocol"
VERSION = 1  # the envelope; a file with a higher version is refused
MAX_BYTES = 64 * 1024
SUFFIX = ".xstars-protocol.json"
PROTOCOL_DIR = Path.home() / ".xstars" / "protocols"

# kind -> settings class with to_settings / from_settings / check
KINDS: dict[str, type] = {"bca-loading": LoadingProtocol}
KIND_LABELS = {"bca-loading": "BCA loading"}
_TEXT_LIMITS = {"name": 80, "author": 80, "description": 1000, "license": 40}


@dataclass
class ProtocolFile:
    """A protocol with the words that describe it."""

    kind: str
    name: str
    settings: Any  # an instance of KINDS[kind]
    author: str = ""
    description: str = ""
    license: str = "CC0-1.0"
    created_with: str = ""
    skipped: list[str] = field(default_factory=list)  # keys this XSTARS did not know

    def payload(self) -> dict[str, Any]:
        from . import __version__

        return {
            "format": FORMAT,
            "version": VERSION,
            "kind": self.kind,
            "name": self.name,
            "author": self.author,
            "description": self.description,
            "license": self.license,
            "created_with": self.created_with or f"XSTARS {__version__}",
            "settings": self.settings.to_settings(),
        }

    def code(self) -> str:
        """A short code for what the protocol does (kind and settings only).

        The same settings give the same code whoever wrote the file and
        whatever it is called, so a results sheet can name the protocol it
        used and anyone can check a file against it.
        """
        canonical = json.dumps(
            {"kind": self.kind, "settings": self.settings.to_settings()},
            sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        )
        return "xp1-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:10]

    def dumps(self) -> str:
        return json.dumps(self.payload(), indent=2, ensure_ascii=False) + "\n"


def loads(text: str) -> ProtocolFile:
    """Read a protocol file; ``ValueError`` says why one is refused.

    Unknown keys are skipped and listed in ``skipped``, so a file from a newer
    XSTARS still opens; a value out of range refuses the whole file, because
    protocol settings decide pipetting volumes.
    """
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError("This is not a protocol file (too large).")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"This is not a protocol file (not JSON: {exc.msg}).") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("This is not an XSTARS protocol file.")
    version = data.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError("The protocol file has no valid version.")
    if version > VERSION:
        raise ValueError(
            f"This protocol file needs a newer XSTARS (format version {version})."
        )
    kind = data.get("kind")
    if kind not in KINDS:
        raise ValueError(f"This XSTARS does not know protocols of kind '{kind}'.")
    texts = {}
    for key, limit in _TEXT_LIMITS.items():
        value = data.get(key, "")
        if not isinstance(value, str) or len(value) > limit:
            raise ValueError(f"The protocol's {key} must be text of at most {limit} characters.")
        texts[key] = value.strip()
    if not texts["name"]:
        raise ValueError("The protocol has no name.")
    settings = data.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("The protocol file has no settings.")
    try:
        protocol, unknown = KINDS[kind].from_settings(settings)
    except TypeError as exc:
        raise ValueError(f"The protocol's settings are not valid ({exc}).") from None
    problems = protocol.problems()
    if problems:
        raise ValueError("The protocol's settings are not valid: " + "; ".join(problems) + ".")
    envelope = {"format", "version", "kind", "settings", "created_with", *_TEXT_LIMITS}
    skipped = sorted(set(data) - envelope) + [f"settings.{key}" for key in unknown]
    created = data.get("created_with", "")
    return ProtocolFile(
        kind, texts["name"], protocol, texts["author"], texts["description"],
        texts["license"] or "CC0-1.0", created if isinstance(created, str) else "", skipped,
    )


def read(path: str | Path) -> ProtocolFile:
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("This is not a protocol file (too large).")
    return loads(path.read_text(encoding="utf-8"))


def write(protocol: ProtocolFile, path: str | Path) -> Path:
    protocol.settings.check()
    path = Path(path)
    path.write_text(protocol.dumps(), encoding="utf-8")
    return path


def file_name(name: str) -> str:
    """A safe file name for a protocol called *name*."""
    stem = re.sub(r"[^\w.\- ]+", "", name, flags=re.UNICODE).strip().replace(" ", "-")
    stem = stem.lstrip(".-")  # no hidden files, no option-like names
    return (stem[:60] or "protocol") + SUFFIX


# -- the protocols kept on this computer ---------------------------------------


BUILTIN_NAME = "BCA: 2 µg/µL in 100 µL, 5× buffer, PBS"


def builtin(kind: str = "bca-loading") -> list[ProtocolFile]:
    """The protocols that come with XSTARS (the default settings, named)."""
    if kind != "bca-loading":
        return []
    return [ProtocolFile(
        "bca-loading", BUILTIN_NAME, LoadingProtocol(), author="XSTARS",
        description=(
            "Samples diluted 5x for the BCA assay; standards in mg/mL; each "
            "sample made up to 100 uL at 2 ug/uL with 5x loading buffer and PBS."
        ),
    )]


def saved(kind: str = "bca-loading", folder: Path | None = None) -> list[ProtocolFile]:
    """Protocols saved or imported on this computer; unreadable files are skipped."""
    folder = folder or PROTOCOL_DIR
    found = []
    if folder.is_dir():
        for path in sorted(folder.glob("*" + SUFFIX)):
            try:
                protocol = read(path)
            except (OSError, ValueError):
                continue
            if protocol.kind == kind:
                found.append(protocol)
    return found


def keep(protocol: ProtocolFile, folder: Path | None = None) -> Path:
    """Save *protocol* among this computer's protocols.

    A protocol with the same name is replaced. Different names that make
    the same file name ("Lab 3" and "Lab-3", or names that differ only in
    case on a case-insensitive disk) get files of their own.
    """
    folder = folder or PROTOCOL_DIR
    folder.mkdir(parents=True, exist_ok=True)
    taken: set[str] = set()  # file names, casefolded
    for path in sorted(folder.glob("*" + SUFFIX)):
        taken.add(path.name.casefold())
        try:
            other = read(path)
        except (OSError, ValueError):
            continue  # someone else's broken file: leave it alone
        if (other.kind, other.name) == (protocol.kind, protocol.name):
            return write(protocol, path)
    stem = file_name(protocol.name)[: -len(SUFFIX)]
    for number in range(1, 1000):
        name = stem + (f"-{number}" if number > 1 else "") + SUFFIX
        if name.casefold() not in taken:
            return write(protocol, folder / name)
    raise ValueError("Too many protocols with similar names.")


def remove(protocol: ProtocolFile, folder: Path | None = None) -> bool:
    """Delete this computer's copy of *protocol*; False if there was none.

    Built-in protocols have no file, so they always stay.
    """
    folder = folder or PROTOCOL_DIR
    removed = False
    for path in sorted(folder.glob("*" + SUFFIX)) if folder.is_dir() else []:
        try:
            other = read(path)
        except (OSError, ValueError):
            continue
        if (other.kind, other.name) == (protocol.kind, protocol.name):
            path.unlink()
            removed = True
    return removed


def free_name(name: str, taken: set[str]) -> str:
    """*name*, or *name* with a number, that is not in *taken*; at most 80 characters."""
    number = 1
    candidate = name[:80]
    while candidate in taken:
        number += 1
        suffix = f" ({number})"
        candidate = name[: 80 - len(suffix)] + suffix
    return candidate


def available(kind: str = "bca-loading", folder: Path | None = None) -> list[ProtocolFile]:
    """Built-in protocols first, then this computer's, one per name (saved wins)."""
    by_name: dict[str, ProtocolFile] = {}
    for protocol in [*builtin(kind), *saved(kind, folder)]:
        by_name[protocol.name] = protocol
    return list(by_name.values())


# -- what the BCA tool used last ------------------------------------------------

LAST_PATH = Path.home() / ".xstars" / "last_loading.json"


def remember(name: str, enabled: bool, path: Path | None = None) -> None:
    """Remember the protocol last chosen in the BCA tool."""
    path = path or LAST_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": name, "enabled": enabled}), encoding="utf-8")
    except OSError:
        pass  # a convenience only


def last(path: Path | None = None) -> tuple[str, bool]:
    """(protocol name, loading table on) from last time; ("", False) if none."""
    try:
        data = json.loads((path or LAST_PATH).read_text(encoding="utf-8"))
        return str(data.get("name", "")), bool(data.get("enabled", False))
    except (OSError, ValueError, AttributeError):
        return "", False
