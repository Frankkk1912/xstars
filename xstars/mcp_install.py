"""``xstars mcp install``: add the XSTARS MCP server to a client's settings file.

For clients whose servers are listed in a JSON file (the Claude desktop app,
Cursor). Every other setting in the file is kept, and a copy of the file as it
was is saved beside it. Claude Code has its own command, ``claude mcp add``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SERVER = "xstars"
CLIENTS = {"claude": "the Claude desktop app", "cursor": "Cursor"}


def config_paths(client: str) -> list[Path]:
    """Where *client* keeps its MCP servers on this computer.

    More than one only when both Windows versions of Claude have settings here:
    nothing tells which of them the user opens.
    """
    home = Path.home()
    if client == "cursor":
        return [home / ".cursor" / "mcp.json"]
    name = "claude_desktop_config.json"
    if sys.platform == "darwin":
        return [home / "Library" / "Application Support" / "Claude" / name]
    if sys.platform == "win32":
        # The Microsoft Store style package keeps its own copy of AppData.
        local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
        packages = sorted(local.glob("Packages/Claude_*/LocalCache/Roaming/Claude"))
        classic = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming") / "Claude"
        folders = [*packages, *([classic] if classic.is_dir() or not packages else [])]
        return [folder / name for folder in folders]
    return [Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "Claude" / name]


def _uvx() -> str | None:
    """The uvx that is running this, when XSTARS sits in uv's throwaway environment."""
    if "archive-v0" not in Path(sys.prefix).parts and "environments-v2" not in Path(sys.prefix).parts:
        return None
    uv = os.environ.get("UV")
    beside = Path(uv).with_name("uvx.exe" if sys.platform == "win32" else "uvx") if uv else None
    return str(beside) if beside is not None and beside.is_file() else shutil.which("uvx")


def server_entry(mode: str = "both") -> dict[str, Any]:
    """The command that starts this copy of XSTARS, with full paths.

    A desktop app does not see the PATH of a terminal, so a bare ``xstars`` or
    ``uvx`` would not be found.
    """
    tail = ["mcp"] + ([] if mode == "both" else ["--mode", mode])
    if getattr(sys, "frozen", False):  # the Windows installer's own program
        return {"command": str(Path(sys.executable).with_name("xstars-mcp.exe")), "args": tail[1:]}
    uvx = _uvx()
    if uvx:
        python = f"{sys.version_info.major}.{sys.version_info.minor}"
        return {"command": uvx,
                "args": ["--python", python, "--from", "xstars[mcp]", "xstars", *tail]}
    return {"command": sys.executable, "args": ["-m", "xstars.cli", *tail]}


def install(path: Path, entry: dict[str, Any]) -> Path | None:
    """Write *entry* into the settings file at *path*; return the backup, if one was made."""
    settings: Any = {}
    text = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
    if text.strip():
        try:
            settings = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON ({exc}). Nothing was changed.") from exc
    if not isinstance(settings, dict) or not isinstance(settings.get("mcpServers", {}), dict):
        raise ValueError(f"{path} does not look like an MCP settings file. Nothing was changed.")
    settings["mcpServers"] = {**settings.get("mcpServers", {}), SERVER: entry}

    backup = None
    target = Path(os.path.realpath(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    if text:
        backup = target.with_name(f"{target.name}.{datetime.now():%Y%m%d-%H%M%S}.bak")
        shutil.copy2(target, backup)
    temporary = target.with_name(f"{target.name}.xstars-tmp")
    temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if text:
        shutil.copymode(target, temporary)
    os.replace(temporary, target)
    return backup


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="xstars mcp install", description="Add XSTARS to an MCP client's settings file.")
    parser.add_argument("--client", choices=tuple(CLIENTS), default="claude",
                        help="claude: the Claude desktop app (default); cursor: Cursor")
    parser.add_argument("--mode", choices=("both", "file", "excel"), default="both",
                        help="which tools the server offers (see xstars mcp --help)")
    parser.add_argument("--print", action="store_true", dest="show",
                        help="only show what would be added")
    options = parser.parse_args(arguments)
    paths, entry = config_paths(options.client), server_entry(options.mode)
    if options.show:
        for path in paths:
            print(f"File: {path}")
        print(json.dumps({"mcpServers": {SERVER: entry}}, ensure_ascii=False, indent=2))
        return 0
    failed = False
    for path in paths:
        try:
            backup = install(path, entry)
        except (OSError, ValueError) as exc:
            print(f"XSTARS was not added: {exc}", file=sys.stderr)
            failed = True
            continue
        print(f"Added XSTARS to {CLIENTS[options.client]}: {path}")
        if backup is not None:
            print(f"The file as it was: {backup}")
    if failed:
        return 1
    print(f"Quit {CLIENTS[options.client]} completely and open it again to load XSTARS.")
    return 0
