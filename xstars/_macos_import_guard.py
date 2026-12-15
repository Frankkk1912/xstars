"""Keep the bundled macOS runtime out of other apps' data folders on import.

xlwings' ``RunPython`` prepends the folders of the active workbook and of the
add-in to ``sys.path`` before ``import xstars.main``. On macOS the add-in lives in
``~/Library/Group Containers/UBF8T346G9.Office/...`` (Excel's startup folder).
The first import that scans that folder makes macOS 15+ ask "Microsoft Excel
would like to access data from other apps" (TCC ``SystemPolicyAppData``). The
alert can open behind Excel's window, and until someone answers it Python sits
in ``os.listdir`` and Excel shows "Running..." for a minute or more.

XSTARS never imports code from those folders: it is installed in the runtime's
own site-packages. The macOS installer loads this module at interpreter start
(a ``.pth`` file in site-packages), and it registers a path hook that answers
"nothing here" for ``sys.path`` entries inside ``~/Library/Group Containers``
and ``~/Library/Containers``, without listing them. Every other entry goes to
the normal importers.
"""

from __future__ import annotations

import os
import sys

PTH_NAME = "xstars-macos-import-guard.pth"
PTH_LINE = "import xstars._macos_import_guard as _xstars_guard; _xstars_guard.install()\n"


def protected_roots(home: str | None = None) -> tuple[str, ...]:
    """Folders whose contents belong to other apps (lower-cased, trailing slash)."""
    home = home if home is not None else os.path.expanduser("~")
    library = os.path.join(home, "Library")
    return tuple(
        os.path.join(library, name).rstrip(os.sep).lower() + os.sep
        for name in ("Group Containers", "Containers")
    )


def is_protected(path: str, roots: tuple[str, ...]) -> bool:
    """True for a path inside one of *roots* (macOS file names ignore case)."""
    try:
        text = os.fspath(path)
    except TypeError:
        return False
    if not isinstance(text, str) or not text:
        return False
    candidate = os.path.normpath(text).lower() + os.sep
    return candidate.startswith(roots)


class EmptyFinder:
    """A path entry finder that finds nothing and never touches the disk."""

    def find_spec(self, fullname, target=None):  # noqa: D401 - importlib protocol
        return None

    def invalidate_caches(self) -> None:
        return None


class _ProtectedPathHook:
    """``sys.path_hooks`` entry: claim protected folders, pass on everything else."""

    def __init__(self, roots: tuple[str, ...]):
        self.roots = roots

    def __call__(self, path):
        if is_protected(path, self.roots):
            return EmptyFinder()
        raise ImportError("not an app-data folder")  # next hook handles it

    def __repr__(self) -> str:
        return "xstars._macos_import_guard path hook"


def install(platform: str | None = None, home: str | None = None) -> bool:
    """Register the hook once (macOS only). Returns True when it is active."""
    if (platform or sys.platform) != "darwin":
        return False
    if any(isinstance(hook, _ProtectedPathHook) for hook in sys.path_hooks):
        return True
    sys.path_hooks.insert(0, _ProtectedPathHook(protected_roots(home)))
    for entry in list(sys.path_importer_cache):
        if isinstance(entry, str) and is_protected(entry, sys.path_hooks[0].roots):
            del sys.path_importer_cache[entry]
    return True
