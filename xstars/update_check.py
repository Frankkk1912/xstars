"""Tell the user when a newer XSTARS is out (from 1.7). Never installs anything.

At most once a day, a background thread asks GitHub for the latest release
and keeps the answer in ``~/.xstars/update_check.json``. The settings window
shows one gray line with a download link when that release is newer than
this one. Offline, blocked or slow (3 s), the check gives up silently. The
"Tell me about new versions" box (Export tab) turns it off.

The request sends nothing but the XSTARS version in the User-Agent.
"""

from __future__ import annotations

import json
import re
import ssl
import threading
import time
import urllib.request
from contextlib import suppress
from pathlib import Path
from typing import Any

from . import __version__

LATEST_RELEASE_URL = "https://api.github.com/repos/Frankkk1912/xstars/releases/latest"
RELEASES_PAGE = "https://github.com/Frankkk1912/xstars/releases/latest"
STATE_PATH = Path.home() / ".xstars" / "update_check.json"
CHECK_INTERVAL_SECONDS = 24 * 60 * 60
TIMEOUT_SECONDS = 3.0

_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)$")
_lock = threading.Lock()
_running: threading.Thread | None = None


def parse_version(text: str) -> tuple[int, int, int] | None:
    """``"v1.7.0"`` or ``"1.7.0"`` as numbers; None for anything else (betas)."""
    match = _VERSION_RE.fullmatch(str(text).strip())
    return tuple(int(part) for part in match.groups()) if match else None  # type: ignore[return-value]


def is_newer(latest: str, current: str = __version__) -> bool:
    new, old = parse_version(latest), parse_version(current)
    return bool(new and old and new > old)


def _read_state(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _write_state(path: Path, state: dict[str, Any]) -> None:
    with suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state), encoding="utf-8")


def notice(path: Path | None = None, current: str = __version__) -> tuple[str, str] | None:
    """``(text, url)`` for the settings window, or None when up to date."""
    state = _read_state(path or STATE_PATH)
    latest = str(state.get("latest", ""))
    if not is_newer(latest, current):
        return None
    url = str(state.get("url") or RELEASES_PAGE)
    if not url.startswith("https://github.com/"):
        url = RELEASES_PAGE
    shown = latest.lstrip("v")
    return f"XSTARS {shown} is available (you have {current}). Download", url


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore[import-not-found]

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001 - fall back to the system's certificates
        return ssl.create_default_context()


def fetch_latest(timeout: float = TIMEOUT_SECONDS) -> tuple[str, str]:
    """The latest release's tag and page from GitHub. Raises on any failure."""
    request = urllib.request.Request(
        LATEST_RELEASE_URL,
        headers={"Accept": "application/vnd.github+json", "User-Agent": f"XSTARS/{__version__}"},
    )
    with urllib.request.urlopen(request, timeout=timeout, context=_ssl_context()) as response:
        data = json.loads(response.read(200_000).decode("utf-8"))
    return str(data["tag_name"]), str(data.get("html_url") or RELEASES_PAGE)


def due(path: Path | None = None, now: float | None = None) -> bool:
    checked = _read_state(path or STATE_PATH).get("checked_at", 0)
    now = time.time() if now is None else now
    try:
        return not (0 <= now - float(checked) < CHECK_INTERVAL_SECONDS)
    except (TypeError, ValueError):
        return True


def check_now(path: Path | None = None, fetch: Any = None) -> None:
    """Ask GitHub and remember the answer; silent on any failure."""
    path = path or STATE_PATH
    fetch = fetch or fetch_latest
    state = _read_state(path)
    state["checked_at"] = time.time()  # a failed try also waits a day
    try:
        latest, url = fetch()
    except Exception:  # noqa: BLE001 - offline or blocked: say nothing
        _write_state(path, state)
        return
    state.update(latest=latest, url=url)
    _write_state(path, state)


def start_background_check(path: Path | None = None, fetch: Any = None) -> threading.Thread | None:
    """Start ``check_now`` in a daemon thread if a day has passed; else None."""
    global _running
    path = path or STATE_PATH
    with _lock:
        if _running is not None and _running.is_alive():
            return _running
        if not due(path):
            return None
        _running = threading.Thread(
            target=check_now, args=(path, fetch), name="xstars-update-check", daemon=True
        )
        _running.start()
        return _running
