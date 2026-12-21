"""Register the Excel add-in from the Microsoft Store (MSIX) package.

A Store package has no install or uninstall scripts, and Windows redirects what
a packaged app writes to the registry and to AppData into a private copy that
Excel never sees. So nothing here writes to either:

* the add-in file is copied to ``~/.xstars/addin``, which is not redirected;
* Excel itself is asked, over COM, to add it, and Excel saves its own setting.

``xstars.exe`` without arguments (the Start menu entry) runs :func:`main`. After
an uninstall, the add-in finds ``xstars.exe`` gone the next time Excel starts
and removes itself (see ``installer/msix/store_addin.bas``).
"""

from __future__ import annotations

import ctypes
import filecmp
import shutil
import sys
from pathlib import Path
from typing import Any

ADDIN_NAME = "XSTARS-Store.xlam"
ADDIN_DIR = Path.home() / ".xstars" / "addin"
_APPMODEL_ERROR_NO_PACKAGE = 15700


def is_packaged() -> bool:
    """True when this process runs from an installed MSIX package."""
    if sys.platform != "win32":
        return False
    length = ctypes.c_uint32(0)
    code = ctypes.windll.kernel32.GetCurrentPackageFullName(ctypes.byref(length), None)
    return code != _APPMODEL_ERROR_NO_PACKAGE


def bundled_addin() -> Path:
    """The add-in shipped next to the ``xstars`` program folder."""
    return Path(sys.executable).resolve().parent.parent / ADDIN_NAME


def copy_addin(source: Path, folder: Path = ADDIN_DIR) -> Path:
    """Copy the add-in where Excel can open it; keep an identical copy as is.

    An open add-in is locked. An older one then stays until the next run.
    """
    target = folder / ADDIN_NAME
    if target.is_file() and filecmp.cmp(source, target, shallow=False):
        return target
    folder.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(source, target)
    except PermissionError:
        if not target.is_file():
            raise
    return target


def register(excel: Any, addin: Path) -> None:
    """Have Excel add and switch on *addin*. ``AddIns.Add`` needs an open workbook."""
    scratch = excel.Workbooks.Add() if excel.Workbooks.Count == 0 else None
    try:
        excel.AddIns.Add(str(addin), False).Installed = True
    finally:
        if scratch is not None:
            scratch.Close(False)


def unregister(excel: Any) -> bool:
    """Switch the add-in off. True if Excel knew it."""
    for addin in excel.AddIns:
        if str(addin.Name).lower() == ADDIN_NAME.lower():
            addin.Installed = False
            return True
    return False


def _excel() -> tuple[Any, bool]:
    """The running Excel, or a hidden new one; the flag says it is ours to quit."""
    import pythoncom
    import win32com.client

    try:
        excel, ours = win32com.client.GetActiveObject("Excel.Application"), False
    except pythoncom.com_error:
        excel, ours = win32com.client.DispatchEx("Excel.Application"), True
    # WPS answers to Excel's name too, and cannot use this add-in.
    if any(name in str(excel.Path).lower() for name in ("wps office", "kingsoft")):
        if ours:
            excel.Quit()
        raise RuntimeError("Microsoft Excel was not found (WPS Office answered instead).")
    return excel, ours


def _tell(text: str, error: bool = False) -> None:
    ctypes.windll.user32.MessageBoxW(None, text, "XSTARS", 0x10 if error else 0x40)


def main(arguments: list[str]) -> int:
    """``setup [--remove] [--quiet]``: add the add-in to Excel, or take it out."""
    quiet = "--quiet" in arguments
    try:
        excel, ours = _excel()
        try:
            if "--remove" in arguments:
                unregister(excel)
                text = "XSTARS was removed from Excel. You can now uninstall it."
            else:
                register(excel, copy_addin(bundled_addin()))
                text = "XSTARS is ready. Open Excel and look for the XSTARS tab."
        finally:
            if ours:
                excel.Quit()
        if "--remove" in arguments:
            (ADDIN_DIR / ADDIN_NAME).unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001 - the user sees every failure here
        from .error_log import log_error

        log_error("Store setup", f"{type(exc).__name__}: {exc}")
        if not quiet:
            _tell(f"XSTARS could not set up its Excel add-in.\n\n{exc}", error=True)
        return 1
    if not quiet:
        _tell(text)
    return 0
