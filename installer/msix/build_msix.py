#!/usr/bin/env python
"""Build the XSTARS Store package (MSIX, Excel edition). Trial: not released.

Needs ``dist/xstars`` from ``installer/excel/build_installer.py`` and, for the
add-in, real Excel for Windows. The package is unsigned: the Store signs what it
publishes. To try it on Windows 11, from an administrator PowerShell:

    Add-AppxPackage -AllowUnsigned -Path installer\\msix\\output\\XSTARS_vX.Y.Z_Store.msix

Usage: .venv/Scripts/python.exe installer/msix/build_msix.py [--skip-xlam]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent.parent
MSIX_DIR = ROOT / "installer" / "msix"
XLAM_NAME = "XSTARS-Store.xlam"
# Windows accepts an unsigned package only with this marker in its publisher.
UNSIGNED = "OID.2.25.311729368913984317654407730594956997722=1"
CONTENT_TYPES = {".png": "image/png", ".exe": "application/x-msdownload", ".dll": "application/x-msdownload"}


def store_macros() -> str:
    """The Excel add-in's macros with the Store way to find and remove the program."""
    source = (ROOT / "ribbon" / "ribbon_callbacks_installed.bas").read_text(encoding="utf-8")
    replacement = (MSIX_DIR / "store_addin.bas").read_text(encoding="utf-8")
    text, count = re.subn(
        r"Private Function ExePath\(\) As String\n.*?\nEnd Function\n",
        lambda _match: replacement, source, flags=re.S,
    )
    if count != 1:
        raise RuntimeError("ExePath() not found in ribbon_callbacks_installed.bas")
    return text


def build_xlam(target: Path) -> None:
    sys.path.insert(0, str(ROOT / "installer" / "excel"))
    import build_installer as excel_build

    macros = target.parent / "store_callbacks.bas"
    macros.write_text(store_macros(), encoding="utf-8", newline="\r\n")
    excel_build.build_xlam_win(target, macros)


def write_logos(folder: Path) -> None:
    """Plain placeholder tiles; the Store listing needs real artwork."""
    from PIL import Image, ImageDraw, ImageFont

    folder.mkdir(parents=True, exist_ok=True)
    for name, size in (("StoreLogo", 50), ("Square44x44Logo", 44), ("Square150x150Logo", 150)):
        image = Image.new("RGBA", (size, size), "#1f6f5c")
        ImageDraw.Draw(image).text((size / 2, size / 2), "X", fill="white", anchor="mm",
                                   font=ImageFont.load_default(size * 0.6))
        image.save(folder / f"{name}.png")


def package_files(program: Path, xlam: Path, assets: Path) -> list[tuple[str, Path]]:
    files = [(f"xstars/{p.relative_to(program).as_posix()}", p) for p in sorted(program.rglob("*")) if p.is_file()]
    files.append((XLAM_NAME, xlam))
    files += [(f"Assets/{p.name}", p) for p in sorted(assets.glob("*.png"))]
    return files


def write_package(target: Path, manifest: Path, files: list[tuple[str, Path]]) -> None:
    """Write the MSIX with the packaging API built into Windows (no SDK needed)."""
    import ctypes
    from ctypes import POINTER, byref, c_int, c_void_p, c_wchar_p
    from uuid import UUID

    import pythoncom

    pythoncom.CoInitialize()
    ole32, shlwapi, urlmon = ctypes.oledll.ole32, ctypes.oledll.shlwapi, ctypes.oledll.urlmon

    class Settings(ctypes.Structure):
        _fields_ = [("force_zip32", c_int), ("hash_method", c_void_p)]

    def guid(text: str) -> ctypes.Array:
        return (ctypes.c_ubyte * 16).from_buffer_copy(UUID(text).bytes_le)

    def call(obj: c_void_p, slot: int, types: tuple, *values: object) -> int:
        table = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.HRESULT, c_void_p, *types)(table[slot])(obj, *values)

    def release(obj: c_void_p) -> None:
        table = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)(table[2])(obj)

    def stream(path: Path, mode: int = 0x20) -> c_void_p:  # read, share deny write
        out = c_void_p()
        shlwapi.SHCreateStreamOnFileEx(c_wchar_p(str(path)), mode, 0x80, bool(mode & 0x1000), None, byref(out))
        return out

    factory, writer, method = c_void_p(), c_void_p(), c_void_p()
    ole32.CoCreateInstance(
        guid("5842a140-ff9f-4166-8f5c-62f5b7b0c781"), None, 1,
        guid("beb94909-e451-438b-b5a7-d79e767b75d8"), byref(factory),
    )
    urlmon.CreateUri(c_wchar_p("http://www.w3.org/2001/04/xmlenc#sha256"), 1, None, byref(method))
    output = stream(target, 0x1000 | 0x1 | 0x10)  # create, write, share exclusive
    call(factory, 3, (c_void_p, POINTER(Settings), POINTER(c_void_p)),
         output, byref(Settings(0, method)), byref(writer))
    for name, path in files:
        source = stream(path)
        kind = CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        call(writer, 3, (c_wchar_p, c_wchar_p, c_int, c_void_p), name.replace("/", "\\"), kind, 1, source)
        release(source)
    source = stream(manifest)
    call(writer, 4, (c_void_p,), source)
    for obj in (source, writer, output, method, factory):
        release(obj)


def render_manifest(name: str, publisher: str, publisher_name: str, version: str) -> str:
    text = (MSIX_DIR / "AppxManifest.xml.in").read_text(encoding="utf-8")
    values = {"NAME": name, "PUBLISHER": publisher, "PUBLISHER_NAME": publisher_name, "VERSION": f"{version}.0"}
    for key, value in values.items():
        text = text.replace(f"@{key}@", escape(value, {'"': "&quot;"}))
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-xlam", action="store_true", help="use the add-in built before")
    parser.add_argument("--name", default="XSTARS.Trial", help="identity name from Partner Center")
    parser.add_argument("--publisher", default=f"CN=XSTARS Trial, {UNSIGNED}", help="publisher from Partner Center")
    parser.add_argument("--publisher-name", default="XSTARS trial build")
    args = parser.parse_args()

    program = ROOT / "dist" / "xstars"
    if not (program / "xstars.exe").is_file():
        raise SystemExit("dist/xstars is missing: run installer/excel/build_installer.py --skip-xlam --skip-package")
    init = (ROOT / "xstars" / "__init__.py").read_text(encoding="utf-8")
    version = re.search(r'__version__\s*=\s*["\'](.+?)["\']', init).group(1)
    output = MSIX_DIR / "output"
    output.mkdir(exist_ok=True)
    xlam = output / XLAM_NAME
    if not args.skip_xlam:
        build_xlam(xlam)
    write_logos(output / "Assets")
    target = output / f"XSTARS_v{version}_Store.msix"
    manifest = output / "AppxManifest.xml"
    manifest.write_text(render_manifest(args.name, args.publisher, args.publisher_name, version), encoding="utf-8")
    target.unlink(missing_ok=True)
    write_package(target, manifest, package_files(program, xlam, output / "Assets"))
    print(f"OK: {target} ({target.stat().st_size / 1048576:.1f} MB)")


if __name__ == "__main__":
    main()
