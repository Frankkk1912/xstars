"""Local error log, so an error that only flashed by can still be looked up."""

from __future__ import annotations

import os
import platform
import traceback
from datetime import datetime
from pathlib import Path

from . import __version__

DEFAULT_LOG_PATH = Path.home() / ".xstars" / "logs" / "error.log"
MAX_BYTES = 512 * 1024


def log_error(source: str, message: str) -> None:
    """Append *message* and the active traceback, if any. Never raises.

    The file stays on this computer. At ``MAX_BYTES`` it becomes
    ``error.log.1``, replacing the previous one.
    """
    try:
        path = DEFAULT_LOG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size >= MAX_BYTES:
            os.replace(path, path.with_name(path.name + ".1"))
        detail = traceback.format_exc()
        entry = (
            f"=== {datetime.now().astimezone().isoformat(timespec='seconds')} "
            f"XSTARS {__version__} | {platform.platform()} | {source}\n{message}\n"
        )
        # An unexpected error already carries its traceback as the message.
        if not detail.startswith("NoneType") and detail.strip() not in message:
            entry += detail
        with path.open("a", encoding="utf-8") as stream:
            stream.write(entry + "\n")
    except Exception:  # noqa: BLE001 - logging must not hide the real error
        return
