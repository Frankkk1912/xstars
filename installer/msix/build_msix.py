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
import base64
import hashlib
import re
import sys
import urllib.parse
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

ROOT = Path(__file__).resolve().parent.parent.parent
MSIX_DIR = ROOT / "installer" / "msix"
XLAM_NAME = "XSTARS-Store.xlam"
BLOCK = 65536
# Windows accepts an unsigned package only with this marker in its publisher.
UNSIGNED = "OID.2.25.311729368913984317654407730594956997722=1"
CONTENT_TYPES = {
    "png": "image/png", "exe": "application/x-msdownload", "dll": "application/x-msdownload",
    "xml": "application/vnd.ms-appx.manifest+xml",
}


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


def write_package(target: Path, manifest: str, files: list[tuple[str, Path]]) -> None:
    """Write an MSIX: a zip with a hash list of every file, in 64 KB blocks.

    Done here so that the build does not need the Windows SDK. Files are stored
    uncompressed, which keeps the hash list simple; the Store recompresses.
    """
    blocks: list[str] = []
    extensions: set[str] = set()
    plain: list[str] = []
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED, allowZip64=True) as package:

        def add(name: str, data: bytes, listed: bool = True) -> None:
            encoded = urllib.parse.quote(name, safe="/!$&'()+,;=@-._~")
            info = zipfile.ZipInfo(encoded, (2026, 1, 1, 0, 0, 0))
            package.writestr(info, data)
            if not listed:
                return
            hashes = "".join(
                f'<Block Hash="{base64.b64encode(hashlib.sha256(data[i:i + BLOCK]).digest()).decode()}"/>'
                for i in range(0, len(data), BLOCK)
            )
            header = 30 + len(info.filename.encode("utf-8"))
            path = quoteattr(name.replace("/", "\\"))
            blocks.append(f'<File Name={path} Size="{len(data)}" LfhSize="{header}">{hashes}</File>')

        for name, path in files:
            add(name, path.read_bytes())
            stem, dot, extension = name.rpartition("/")[2].rpartition(".")
            if dot and stem and re.fullmatch(r"[A-Za-z0-9_-]+", extension):
                extensions.add(extension.lower())
            else:
                plain.append(name)
        add("AppxManifest.xml", manifest.encode("utf-8"))
        block_map = (
            '<?xml version="1.0" encoding="UTF-8" standalone="no"?>'
            '<BlockMap xmlns="http://schemas.microsoft.com/appx/2010/blockmap"'
            ' HashMethod="http://www.w3.org/2001/04/xmlenc#sha256">' + "".join(blocks) + "</BlockMap>"
        )
        add("AppxBlockMap.xml", block_map.encode("utf-8"), listed=False)
        types = "".join(
            f'<Default Extension="{e}" ContentType="{CONTENT_TYPES.get(e, "application/octet-stream")}"/>'
            for e in sorted(extensions - {"xml"})
        )
        # Plain .xml data files are not manifests: only the package's own are.
        types += '<Default Extension="xml" ContentType="application/vnd.ms-appx.manifest+xml"/>'
        types += "".join(
            f'<Override PartName={quoteattr("/" + urllib.parse.quote(n))} ContentType="application/octet-stream"/>'
            for n in plain
        )
        types += '<Override PartName="/AppxBlockMap.xml" ContentType="application/vnd.ms-appx.blockmap+xml"/>'
        add("[Content_Types].xml", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' + types + "</Types>"
        ).encode("utf-8"), listed=False)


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
    write_package(target, render_manifest(args.name, args.publisher, args.publisher_name, version),
                  package_files(program, xlam, output / "Assets"))
    print(f"OK: {target} ({target.stat().st_size / 1048576:.1f} MB)")


if __name__ == "__main__":
    main()
