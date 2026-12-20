#!/usr/bin/env python3
"""Build the unsigned, user-domain XSTARS macOS installer.

The build is a one-way pipeline: prepare the relocatable runtime, assemble a
metadata-free payload archive, then invoke ``pkgbuild`` and ``productbuild``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from defusedxml import ElementTree as DefusedElementTree

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: test loader imports this module
    import tomli as tomllib  # type: ignore[import-not-found]

SCRIPT_DIR = Path(__file__).resolve().parent


def _rmtree(path: Path) -> None:
    """Best-effort recursive removal (never raises)."""
    try:
        shutil.rmtree(path)
    except OSError as exc:
        print(f"warning: cleanup of {path} failed: {exc}", file=sys.stderr)


REPO_ROOT = SCRIPT_DIR.parent.parent
PROJECT_FILE = REPO_ROOT / "pyproject.toml"
LOCK_FILE = SCRIPT_DIR / "runtime.lock.json"
ASSETS_DIR = SCRIPT_DIR / "assets"
DEFAULT_STAGING_DIR = SCRIPT_DIR / "staging"
DISTRIBUTION_TEMPLATE = SCRIPT_DIR / "distribution.xml"
POSTINSTALL_SCRIPT = SCRIPT_DIR / "postinstall.sh"
OUTPUT_DIR = REPO_ROOT / "installer" / "output"
PACKAGE_IDENTIFIER = "com.frank-sysu.xstars"
COMPONENT_PACKAGE_NAME = "XSTARS-component.pkg"
PAYLOAD_ARCHIVE_NAME = "XSTARS-payload.tar.gz"
XLWINGS_CONF_NAME = "xlwings.conf"
STAGING_MANIFEST_NAME = "manifest.json"
# Must match xstars/_macos_import_guard.py (PTH_NAME, PTH_LINE); a test checks.
IMPORT_GUARD_PTH_NAME = "xstars-macos-import-guard.pth"
IMPORT_GUARD_PTH_LINE = (
    "import xstars._macos_import_guard as _xstars_guard; _xstars_guard.install()\n"
)
STAGING_HASH_PATHS = (
    "bin/XSTARS.xlam",
    "bin/XSTARS_mac.xlsm",
    "bin/xlwings.applescript",
)
XLWINGS_APPLESCRIPT_VERSION_PATTERN = re.compile(
    r"^xlwings-(?P<version>[^/]+)\.applescript$",
    flags=re.IGNORECASE,
)
XLWINGS_VBA_VERSION_PATTERN = re.compile(
    r"^\s*'Version:\s*(?P<version>\S+)\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
XLWINGS_INTERPRETER_LINE = (
    '"INTERPRETER_MAC","$HOME/.xstars/runtime/bin/python3"'
)
# xlwings reads the file with VBA ``Input #``, which accepts the key and value
# separated by a comma or by whitespace ("INTERPRETER_MAC" "/path"), and uses
# the first match. Both forms must be replaced, or an old line wins.
INTERPRETER_MAC_PATTERN = re.compile(
    r'^\s*"?INTERPRETER_MAC"?(\s|,)',
    flags=re.IGNORECASE,
)
USER_INSTALL_LOCATION = "/"
DOWNLOAD_CHUNK_SIZE = 1024 * 1024

CommandRunner = Callable[[Sequence[str]], object]
UrlOpener = Callable[[str], Any]


class BuildError(RuntimeError):
    """A fail-closed installer assembly error suitable for CLI display."""


@dataclass(frozen=True)
class RuntimeLock:
    """Pinned python-build-standalone artifact metadata."""

    url: str
    sha256: str
    size: int
    python_version: str
    arch: str
    variant: str
    tag: str

    @property
    def filename(self) -> str:
        """Return the decoded release asset filename from the pinned URL."""
        filename = PurePosixPath(unquote(urlparse(self.url).path)).name
        if not filename:
            raise BuildError("runtime lock URL does not contain an asset filename")
        return filename


@dataclass(frozen=True)
class StagingLayout:
    """Paths produced by the runtime staging pipeline."""

    root: Path
    python: Path
    python_executable: Path
    bin: Path


@dataclass(frozen=True)
class PayloadLayout:
    """Expanded install tree and the single-file component payload."""

    install_tree: Path
    component_root: Path
    archive: Path


@dataclass(frozen=True)
class PackageLayout:
    """Paths produced by the unsigned package build pipeline."""

    component_package: Path
    distribution: Path
    final_package: Path
    payload: PayloadLayout


def read_project_version(project_file: Path = PROJECT_FILE) -> str:
    """Read the canonical project version from pyproject.toml, fail closed."""
    try:
        with project_file.open("rb") as handle:
            document = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise BuildError(f"project metadata not found: {project_file}") from exc
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise BuildError(f"cannot read project metadata {project_file}: {exc}") from exc

    try:
        version = document["project"]["version"]
    except (KeyError, TypeError) as exc:
        raise BuildError(
            f"project.version is missing from project metadata: {project_file}"
        ) from exc
    if not isinstance(version, str) or not version.strip():
        raise BuildError(
            f"project.version must be a non-empty string in project metadata: "
            f"{project_file}"
        )
    return version


def load_runtime_lock(lock_file: Path = LOCK_FILE) -> RuntimeLock:
    """Load and validate the pinned runtime manifest."""
    try:
        document = json.loads(lock_file.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BuildError(f"runtime lock not found: {lock_file}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BuildError(f"cannot read runtime lock {lock_file}: {exc}") from exc

    fields = (
        "url",
        "sha256",
        "size",
        "python_version",
        "arch",
        "variant",
        "tag",
    )
    missing = [field for field in fields if field not in document]
    if missing:
        raise BuildError(
            f"runtime lock {lock_file} is missing fields: {', '.join(missing)}"
        )

    lock = RuntimeLock(**{field: document[field] for field in fields})
    text_fields = (
        lock.url,
        lock.python_version,
        lock.arch,
        lock.variant,
        lock.tag,
    )
    if not all(isinstance(value, str) and value for value in text_fields):
        raise BuildError(f"runtime lock {lock_file} contains empty/non-string fields")
    if (
        not isinstance(lock.sha256, str)
        or len(lock.sha256) != 64
        or any(character not in "0123456789abcdef" for character in lock.sha256)
    ):
        raise BuildError(f"runtime lock {lock_file} contains an invalid SHA256")
    if not isinstance(lock.size, int) or isinstance(lock.size, bool) or lock.size <= 0:
        raise BuildError(f"runtime lock {lock_file} contains an invalid size")
    return lock


def verify_runtime_archive(
    archive: Path,
    lock: RuntimeLock,
    *,
    chunk_size: int = DOWNLOAD_CHUNK_SIZE,
) -> None:
    """Verify a runtime archive's pinned size and SHA256 in one streaming pass."""
    digest = hashlib.sha256()
    actual_size = 0
    try:
        with archive.open("rb") as handle:
            while chunk := handle.read(chunk_size):
                actual_size += len(chunk)
                digest.update(chunk)
    except OSError as exc:
        raise BuildError(f"cannot read runtime archive {archive}: {exc}") from exc

    actual_sha256 = digest.hexdigest()
    mismatches = []
    if actual_size != lock.size:
        mismatches.append(f"size expected={lock.size} actual={actual_size}")
    if actual_sha256 != lock.sha256:
        mismatches.append(f"sha256 expected={lock.sha256} actual={actual_sha256}")
    if mismatches:
        raise BuildError(
            f"runtime archive verification failed for {archive}: "
            + "; ".join(mismatches)
        )


def download_runtime(
    lock: RuntimeLock,
    downloads_dir: Path,
    *,
    opener: UrlOpener | None = None,
    chunk_size: int = DOWNLOAD_CHUNK_SIZE,
) -> Path:
    """Download the pinned runtime, reusing only a verified cached archive."""
    downloads_dir.mkdir(parents=True, exist_ok=True)
    destination = downloads_dir / lock.filename
    if destination.exists():
        try:
            verify_runtime_archive(destination, lock, chunk_size=chunk_size)
        except BuildError as exc:
            print(f"Discarding invalid cached runtime: {exc}", file=sys.stderr)
            destination.unlink()
        else:
            print(f"Reusing verified runtime archive: {destination}")
            return destination

    open_url = opener or urlopen
    temporary = destination.with_name(f".{destination.name}.part")
    temporary.unlink(missing_ok=True)
    print(f"Downloading pinned runtime: {lock.url}")
    try:
        with open_url(lock.url) as response, temporary.open("wb") as output:
            while chunk := response.read(chunk_size):
                output.write(chunk)
        verify_runtime_archive(temporary, lock, chunk_size=chunk_size)
        temporary.replace(destination)
    except BuildError:
        temporary.unlink(missing_ok=True)
        raise
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise BuildError(f"runtime download failed for {lock.url}: {exc}") from exc
    return destination


def extract_runtime(archive: Path, staging_dir: Path) -> Path:
    """Safely replace ``staging/python`` with the archive's runtime tree."""
    python_dir = staging_dir / "python"
    if python_dir.exists():
        _rmtree(python_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(archive, mode="r:*") as bundle:
            members = bundle.getmembers()
            invalid = [
                member.name
                for member in members
                if not PurePosixPath(member.name).parts
                or PurePosixPath(member.name).parts[0] != "python"
            ]
            if invalid:
                raise BuildError(
                    "runtime archive contains entries outside python/: "
                    + ", ".join(invalid[:3])
                )
            bundle.extractall(staging_dir, members=members, filter="data")
    except BuildError:
        _rmtree(python_dir)
        raise
    except (OSError, tarfile.TarError) as exc:
        _rmtree(python_dir)
        raise BuildError(f"cannot extract runtime archive {archive}: {exc}") from exc

    python_executable = python_dir / "bin" / "python3"
    if not python_executable.is_file():
        raise BuildError(
            f"runtime archive did not provide expected interpreter: {python_executable}"
        )
    return python_dir


def default_command_runner(command: Sequence[str]) -> object:
    """Run an external command without shell expansion or recursion."""
    printable = " ".join(str(item) for item in command)
    print(f"$ {printable}")
    return subprocess.run([str(item) for item in command], check=True, text=True)


def _run_checked(
    command: Sequence[str],
    runner: CommandRunner,
    description: str,
) -> object:
    try:
        return runner(command)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise BuildError(f"{description} failed: {exc}") from exc


def ensure_runtime_pip(
    python_executable: Path,
    *,
    runner: CommandRunner = default_command_runner,
) -> None:
    """Ensure pip exists in the standalone runtime."""
    check_command = [str(python_executable), "-m", "pip", "--version"]
    try:
        runner(check_command)
    except subprocess.CalledProcessError:
        _run_checked(
            [str(python_executable), "-m", "ensurepip", "--upgrade"],
            runner,
            "pip bootstrap",
        )
        _run_checked(check_command, runner, "pip availability check")
    except OSError as exc:
        raise BuildError(f"pip availability check failed: {exc}") from exc


def pinned_xlwings_requirement(assets_dir: Path = ASSETS_DIR) -> str:
    """Return the exact pip requirement for xlwings derived from the packaged workbook.

    The pin is read from the ``xlwings.bas`` bridge embedded in ``XSTARS_mac.xlsm``
    so that the staged runtime is guaranteed to carry the same xlwings version as the
    artifact that will be distributed.  There is no second version source: updating
    the workbook automatically updates the pin.
    """
    version = embedded_xlwings_vba_version(assets_dir / "XSTARS_mac.xlsm")
    return f"xlwings=={version}"


def install_project(
    python_executable: Path,
    repo_root: Path,
    *,
    xlwings_requirement: str | None = None,
    runner: CommandRunner = default_command_runner,
) -> None:
    """Install XSTARS and the Excel runtime non-editably into the runtime.

    PyPI's core install does not pull xlwings or ttkbootstrap. The packaged
    Excel app still needs both, so this installs the ``excel`` extra. When
    *xlwings_requirement* is supplied (e.g. ``'xlwings==0.37.0'``) it is
    passed to pip before the project so that the exact bridge version is
    resolved rather than whatever ``>=`` bound the extra would float to.
    """
    argv: list[str] = [
        str(python_executable),
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
    ]
    if xlwings_requirement is not None:
        argv.append(xlwings_requirement)
    argv.append(f"{repo_root}[excel]")
    _run_checked(
        argv,
        runner,
        "runtime dependency installation",
    )


def install_import_guard(python_dir: Path) -> list[Path]:
    """Load xstars._macos_import_guard at runtime start via a .pth file.

    Without it the first RunPython call lists Excel's startup folder (which
    xlwings puts on sys.path) and macOS asks to let Excel access data from
    other apps; Python waits until the alert is answered.
    """
    written = []
    for site_packages in sorted(python_dir.glob("lib/python*/site-packages")):
        if not (site_packages / "xstars").is_dir():
            continue
        target = site_packages / IMPORT_GUARD_PTH_NAME
        try:
            target.write_text(IMPORT_GUARD_PTH_LINE, encoding="utf-8")
        except OSError as exc:
            raise BuildError(f"cannot write {target}: {exc}") from exc
        written.append(target)
    if not written:
        raise BuildError(
            f"no site-packages with xstars under {python_dir} for the import guard"
        )
    return written


def find_xlwings_applescript(python_dir: Path) -> Path:
    """Locate the versioned AppleScript shipped by the installed xlwings wheel."""
    candidates = {
        candidate.resolve()
        for site_packages in python_dir.glob("lib/python*/site-packages")
        for candidate in site_packages.rglob("xlwings*.applescript")
        if candidate.is_file()
    }
    if not candidates:
        raise BuildError(
            f"installed xlwings did not provide xlwings*.applescript under {python_dir}"
        )
    if len(candidates) != 1:
        rendered = ", ".join(str(path) for path in sorted(candidates))
        raise BuildError(f"multiple xlwings AppleScript files found: {rendered}")
    return candidates.pop()


def find_xlwings_custom_addin(python_dir: Path) -> Path:
    """Locate the custom-addin VBA bridge shipped by the installed xlwings wheel."""
    candidates = {
        candidate.resolve()
        for site_packages in python_dir.glob("lib/python*/site-packages")
        for candidate in site_packages.rglob("xlwings_custom_addin.bas")
        if candidate.is_file()
    }
    if not candidates:
        raise BuildError(
            "installed xlwings did not provide xlwings_custom_addin.bas under "
            f"{python_dir}"
        )
    if len(candidates) != 1:
        rendered = ", ".join(str(path) for path in sorted(candidates))
        raise BuildError(f"multiple xlwings custom-addin bridges found: {rendered}")
    return candidates.pop()


def xlwings_applescript_version(applescript: Path) -> str:
    """Read the xlwings version encoded in a wheel AppleScript filename."""
    match = XLWINGS_APPLESCRIPT_VERSION_PATTERN.fullmatch(applescript.name)
    if match is None:
        raise BuildError(
            f"xlwings AppleScript filename does not contain a version: {applescript}"
        )
    return match.group("version")


def embedded_vba_modules(workbook: Path) -> dict[str, str]:
    """Return embedded VBA source keyed by its exported module filename."""
    try:
        from oletools.olevba import VBA_Parser
    except ImportError as exc:
        raise BuildError("oletools is required to validate embedded VBA") from exc

    parser = VBA_Parser(str(workbook))
    modules: dict[str, str] = {}
    try:
        for _, _, module_name, source in parser.extract_macros():
            if not isinstance(module_name, str) or not isinstance(source, str):
                raise BuildError(f"invalid embedded VBA module in {workbook}")
            key = module_name.casefold()
            if key in modules:
                raise BuildError(
                    f"duplicate embedded VBA module {module_name!r} in {workbook}"
                )
            modules[key] = source
    except BuildError:
        raise
    except Exception as exc:
        raise BuildError(f"cannot inspect embedded VBA in {workbook}: {exc}") from exc
    finally:
        parser.close()
    return modules


def _normalized_vba(source: str) -> str:
    """Normalize VBE line endings while preserving all source semantics."""
    return source.replace("\r\n", "\n").rstrip("\n")


def embedded_xlwings_vba_version(workbook: Path) -> str:
    """Read the Version comment from the workbook's embedded xlwings.bas."""
    modules = embedded_vba_modules(workbook)
    sources = [
        source
        for module_name, source in modules.items()
        if module_name.startswith("xlwings")
    ]
    if len(sources) != 1:
        raise BuildError(
            f"expected one embedded xlwings.bas in {workbook}; found {len(sources)}"
        )
    match = XLWINGS_VBA_VERSION_PATTERN.search(sources[0])
    if match is None:
        raise BuildError(f"embedded xlwings.bas has no Version comment: {workbook}")
    return match.group("version")


def validate_xlam_vba(
    xlam: Path,
    *,
    custom_addin_source: Path,
    callbacks_source: Path,
) -> str:
    """Require the add-in to embed its complete, pinned Mac VBA bridge."""
    modules = embedded_vba_modules(xlam)
    required = {
        "ribboncallbacks.bas",
        "xlwings.bas",
        "dictionary.cls",
    }
    missing = sorted(required - modules.keys())
    if missing:
        raise BuildError(
            f"XSTARS.xlam is missing required VBA modules: {', '.join(missing)}"
        )

    try:
        expected_callbacks = callbacks_source.read_text(encoding="utf-8")
        expected_xlwings = custom_addin_source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise BuildError(f"cannot read expected XSTARS.xlam VBA source: {exc}") from exc

    # The add-in must use PROJECT_NAME = "xlwings" so it reads xlwings.conf.
    # xlwings_custom_addin.bas ships with PROJECT_NAME = "myaddin" as a
    # template placeholder; normalise it before comparing.
    expected_xlwings = re.sub(
        r'Public Const PROJECT_NAME As String = "[^"]+"',
        'Public Const PROJECT_NAME As String = "xlwings"',
        expected_xlwings,
    )

    if _normalized_vba(modules["ribboncallbacks.bas"]) != _normalized_vba(
        expected_callbacks
    ):
        raise BuildError("XSTARS.xlam RibbonCallbacks does not match the repo source")
    if _normalized_vba(modules["xlwings.bas"]) != _normalized_vba(expected_xlwings):
        raise BuildError(
            "XSTARS.xlam xlwings.bas is not the installed custom-addin bridge"
        )
    if 'Public Const PROJECT_NAME As String = "xlwings"' not in modules["xlwings.bas"]:
        raise BuildError(
            'XSTARS.xlam xlwings.bas has wrong PROJECT_NAME: must be "xlwings" '
            "so the add-in reads xlwings.conf"
        )

    dictionary = modules["dictionary.cls"]
    dictionary_markers = (
        "#Const UseScriptingDictionaryIfAvailable = True",
        "Private dict_pKeyValues As Collection",
        "Public Property Let CompareMode",
        "Public Function Exists(Key As Variant) As Boolean",
    )
    if not all(marker in dictionary for marker in dictionary_markers):
        raise BuildError(
            "XSTARS.xlam Dictionary.cls is not the expected implementation"
        )

    match = XLWINGS_VBA_VERSION_PATTERN.search(modules["xlwings.bas"])
    if match is None:
        raise BuildError(f"embedded xlwings.bas has no Version comment: {xlam}")
    return match.group("version")


def validate_xlwings_versions(applescript: Path, workbook: Path) -> str:
    """Require the runtime AppleScript and embedded VBA bridge to match."""
    runtime_version = xlwings_applescript_version(applescript)
    embedded_version = embedded_xlwings_vba_version(workbook)
    if runtime_version != embedded_version:
        raise BuildError(
            "xlwings bridge version mismatch: "
            f"runtime AppleScript={runtime_version}, embedded xlwings.bas={embedded_version}"
        )
    return runtime_version


def sha256_file(path: Path, *, chunk_size: int = DOWNLOAD_CHUNK_SIZE) -> str:
    """Return a file's SHA256, reporting unreadable staging content cleanly."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(chunk_size):
                digest.update(chunk)
    except OSError as exc:
        raise BuildError(f"cannot hash staged file {path}: {exc}") from exc
    return digest.hexdigest()


def staging_file_hashes(staging_dir: Path) -> dict[str, str]:
    """Hash the installer artifacts whose exact bytes enter the payload."""
    return {
        relative_path: sha256_file(staging_dir / relative_path)
        for relative_path in STAGING_HASH_PATHS
    }


def write_staging_manifest(
    staging_dir: Path,
    *,
    xstars_version: str,
    xlwings_version: str,
    runtime_lock_sha256: str,
) -> Path:
    """Write the version and content identity of a prepared staging tree."""
    manifest = staging_dir / STAGING_MANIFEST_NAME
    document = {
        "file_hashes": staging_file_hashes(staging_dir),
        "xstars_version": xstars_version,
        "xlwings_version": xlwings_version,
        "runtime_lock_sha256": runtime_lock_sha256,
    }
    try:
        manifest.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise BuildError(f"cannot write staging manifest {manifest}: {exc}") from exc
    return manifest


def read_staged_xstars_version(staging_dir: Path) -> str:
    """Import XSTARS with the staged interpreter and return its real version."""
    staging_dir = staging_dir.resolve()
    python_executable = staging_dir / "python" / "bin" / "python3"
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PYTHONSAFEPATH"] = "1"
    command = [
        str(python_executable),
        "-c",
        (
            "import os, sys, xstars; "
            "prefix = os.path.realpath(sys.prefix); "
            "source = os.path.realpath(xstars.__file__); "
            "assert os.path.commonpath([prefix, source]) == prefix, source; "
            "assert any(type(hook).__module__ == 'xstars._macos_import_guard' "
            "for hook in sys.path_hooks), 'import guard is not active'; "
            "print(xstars.__version__)"
        ),
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            cwd=staging_dir,
            env=environment,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise BuildError(f"staged XSTARS version check failed: {exc}") from exc
    version = result.stdout.strip()
    if not version or "\n" in version:
        raise BuildError(
            f"staged XSTARS version check returned invalid output: {version!r}"
        )
    return version


def validate_staging_manifest(
    staging_dir: Path,
    *,
    xstars_version: str,
    lock_file: Path = LOCK_FILE,
) -> dict[str, Any]:
    """Fail closed if staging content does not match its manifest and pins."""
    manifest = staging_dir / STAGING_MANIFEST_NAME
    try:
        document = json.loads(manifest.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BuildError(
            f"staging manifest is missing; run --prepare-runtime first: {manifest}"
        ) from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BuildError(f"cannot read staging manifest {manifest}: {exc}") from exc

    lock = load_runtime_lock(lock_file)
    expected = {
        "xstars_version": xstars_version,
        "runtime_lock_sha256": lock.sha256,
    }
    mismatches = [
        f"{key} expected={value} actual={document.get(key)}"
        for key, value in expected.items()
        if document.get(key) != value
    ]
    if mismatches:
        raise BuildError("staging manifest mismatch: " + "; ".join(mismatches))

    recorded_hashes = document.get("file_hashes")
    if not isinstance(recorded_hashes, dict):
        raise BuildError("staging manifest has no file_hashes mapping")
    actual_hashes = staging_file_hashes(staging_dir)
    hash_mismatches = [
        f"{path} expected={recorded_hashes.get(path)} actual={actual_digest}"
        for path, actual_digest in actual_hashes.items()
        if recorded_hashes.get(path) != actual_digest
    ]
    if hash_mismatches:
        raise BuildError("staging file hash mismatch: " + "; ".join(hash_mismatches))

    installed_xstars_version = read_staged_xstars_version(staging_dir)
    if installed_xstars_version != xstars_version:
        raise BuildError(
            "staging manifest mismatch: "
            f"xstars_version expected={xstars_version} "
            f"actual={installed_xstars_version}"
        )

    xlwings_version = document.get("xlwings_version")
    if not isinstance(xlwings_version, str) or not xlwings_version:
        raise BuildError("staging manifest has no xlwings_version")
    installed_version = xlwings_applescript_version(
        find_xlwings_applescript(staging_dir / "python")
    )
    workbook_version = embedded_xlwings_vba_version(
        staging_dir / "bin" / "XSTARS_mac.xlsm"
    )
    xlam_version = validate_xlam_vba(
        staging_dir / "bin" / "XSTARS.xlam",
        custom_addin_source=find_xlwings_custom_addin(staging_dir / "python"),
        callbacks_source=REPO_ROOT / "ribbon" / "ribbon_callbacks.bas",
    )
    if (
        installed_version != xlwings_version
        or workbook_version != xlwings_version
        or xlam_version != xlwings_version
    ):
        raise BuildError(
            "staging manifest mismatch: xlwings_version "
            f"expected={xlwings_version} runtime={installed_version} "
            f"workbook={workbook_version} xlam={xlam_version}"
        )
    return document


def assemble_staging(
    staging_dir: Path,
    repo_root: Path = REPO_ROOT,
    assets_dir: Path = ASSETS_DIR,
    *,
    runner: CommandRunner = default_command_runner,
) -> StagingLayout:
    """Install into an extracted runtime and gather M1 binary assets."""
    python_dir = staging_dir / "python"
    python_executable = python_dir / "bin" / "python3"
    if not python_executable.is_file():
        raise BuildError(f"runtime interpreter is missing: {python_executable}")

    ensure_runtime_pip(python_executable, runner=runner)
    install_project(
        python_executable,
        repo_root,
        xlwings_requirement=pinned_xlwings_requirement(assets_dir),
        runner=runner,
    )
    install_import_guard(python_dir)
    applescript = find_xlwings_applescript(python_dir)
    bridge_version = validate_xlwings_versions(
        applescript, assets_dir / "XSTARS_mac.xlsm"
    )
    xlam_version = validate_xlam_vba(
        assets_dir / "XSTARS.xlam",
        custom_addin_source=find_xlwings_custom_addin(python_dir),
        callbacks_source=repo_root / "ribbon" / "ribbon_callbacks.bas",
    )
    if xlam_version != bridge_version:
        raise BuildError(
            "xlwings bridge version mismatch: "
            f"runtime/workbook={bridge_version}, XSTARS.xlam={xlam_version}"
        )

    bin_dir = staging_dir / "bin"
    if bin_dir.exists():
        _rmtree(bin_dir)
    bin_dir.mkdir(parents=True)
    for asset_name in ("XSTARS.xlam", "XSTARS_mac.xlsm"):
        source = assets_dir / asset_name
        if not source.is_file():
            raise BuildError(f"required installer asset is missing: {source}")
        shutil.copy2(source, bin_dir / asset_name)
    shutil.copy2(applescript, bin_dir / "xlwings.applescript")

    return StagingLayout(
        root=staging_dir,
        python=python_dir,
        python_executable=python_executable,
        bin=bin_dir,
    )


def prepare_runtime(
    staging_dir: Path,
    *,
    lock_file: Path = LOCK_FILE,
    repo_root: Path = REPO_ROOT,
    assets_dir: Path = ASSETS_DIR,
    opener: UrlOpener | None = None,
    runner: CommandRunner = default_command_runner,
) -> StagingLayout:
    """Download, verify, extract, install, and gather the M1 staging tree."""
    lock = load_runtime_lock(lock_file)
    archive = download_runtime(lock, staging_dir / "downloads", opener=opener)
    extract_runtime(archive, staging_dir)
    layout = assemble_staging(
        staging_dir,
        repo_root=repo_root,
        assets_dir=assets_dir,
        runner=runner,
    )
    write_staging_manifest(
        staging_dir,
        xstars_version=read_project_version(repo_root / "pyproject.toml"),
        xlwings_version=xlwings_applescript_version(
            find_xlwings_applescript(layout.python)
        ),
        runtime_lock_sha256=lock.sha256,
    )
    return layout


def staging_layout(staging_dir: Path) -> StagingLayout:
    """Validate and describe an existing runtime staging tree."""
    python_dir = staging_dir / "python"
    python_executable = python_dir / "bin" / "python3"
    bin_dir = staging_dir / "bin"
    required = (
        python_executable,
        bin_dir / "XSTARS.xlam",
        bin_dir / "XSTARS_mac.xlsm",
        bin_dir / "xlwings.applescript",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise BuildError(
            "runtime staging is incomplete; run --prepare-runtime first; missing: "
            + ", ".join(missing)
        )
    return StagingLayout(
        root=staging_dir,
        python=python_dir,
        python_executable=python_executable,
        bin=bin_dir,
    )


def scan_office_metadata(artifact: Path) -> None:
    """Fail if an Office artifact contains metadata or malformed XML parts."""
    try:
        with ZipFile(artifact) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                content = archive.read(member)
                if b"x15ac:absPath" in content:
                    raise BuildError(
                        f"forbidden x15ac:absPath metadata in "
                        f"{artifact}:{member.filename}"
                    )
                # OPC XML parts (and .rels) must be well-formed. A namespace
                # prefix referenced but never declared (e.g. a hand-stripped
                # x15ac:absPath that also removed xmlns:mc) makes Excel
                # silently refuse to load the whole artifact.
                if member.filename.endswith((".xml", ".rels")):
                    try:
                        DefusedElementTree.fromstring(content)
                    except DefusedElementTree.ParseError as exc:
                        raise BuildError(
                            f"malformed XML part {member.filename} in {artifact}: {exc}"
                        ) from exc
    except (OSError, BadZipFile) as exc:
        raise BuildError(f"cannot inspect Office artifact {artifact}: {exc}") from exc


def find_macos_metadata(root: Path) -> list[Path]:
    """Return AppleDouble and Finder metadata paths below a tree."""
    return [
        path
        for path in root.rglob("*")
        if path.name == ".DS_Store" or path.name.startswith("._")
    ]


def scan_payload_tree(root: Path) -> None:
    """Reject AppleDouble/Finder debris and leaked Office path metadata."""
    if not root.is_dir():
        raise BuildError(f"payload tree is missing: {root}")
    forbidden = find_macos_metadata(root)
    if forbidden:
        raise BuildError(
            "payload contains forbidden macOS metadata: "
            + ", ".join(str(path) for path in forbidden[:5])
        )
    office_artifact_names = {"XSTARS.xlam", "XSTARS_mac.xlsm"}
    for artifact in root.rglob("*"):
        if artifact.is_file() and artifact.name in office_artifact_names:
            scan_office_metadata(artifact)


def assemble_install_tree(
    staging_dir: Path,
    install_tree_root: Path,
    *,
    uninstall_script: Path | None = None,
) -> Path:
    """Assemble the final ``Library/Application Support/XSTARS`` tree."""
    staging = staging_layout(staging_dir)
    if install_tree_root.exists():
        _rmtree(install_tree_root)

    destination = install_tree_root / "Library" / "Application Support" / "XSTARS"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(staging.python, destination / "python", symlinks=True)

    bin_dir = destination / "bin"
    templates_dir = destination / "Templates"
    bin_dir.mkdir()
    templates_dir.mkdir()
    for asset_name in ("XSTARS.xlam", "xlwings.applescript", "XSTARS_mac.xlsm"):
        shutil.copy2(staging.bin / asset_name, bin_dir / asset_name)
    shutil.copy2(staging.bin / "XSTARS_mac.xlsm", templates_dir / "XSTARS_mac.xlsm")
    if uninstall_script is not None and uninstall_script.is_file():
        shutil.copy2(uninstall_script, destination / "uninstall.sh")

    scan_payload_tree(install_tree_root)
    return destination


def payload_tar_command(install_tree: Path, archive: Path) -> list[str]:
    """Return the metadata-stripping tar command used for the payload."""
    return [
        "/usr/bin/env",
        "COPYFILE_DISABLE=1",
        "/usr/bin/tar",
        "--no-xattrs",
        "--no-mac-metadata",
        "-czf",
        str(archive),
        "-C",
        str(install_tree.parent),
        install_tree.name,
    ]


def validate_payload_archive(archive: Path) -> None:
    """Validate payload archive structure without extracting it."""
    try:
        with tarfile.open(archive, mode="r:gz") as bundle:
            names = [PurePosixPath(member.name) for member in bundle.getmembers()]
    except (OSError, tarfile.TarError) as exc:
        raise BuildError(f"cannot inspect payload archive {archive}: {exc}") from exc

    forbidden = [
        str(path)
        for path in names
        if any(part == ".DS_Store" or part.startswith("._") for part in path.parts)
    ]
    if forbidden:
        raise BuildError(
            "payload archive contains forbidden macOS metadata: "
            + ", ".join(forbidden[:5])
        )
    required = {
        PurePosixPath("XSTARS/python"),
        PurePosixPath("XSTARS/bin/XSTARS.xlam"),
        PurePosixPath("XSTARS/bin/xlwings.applescript"),
        PurePosixPath("XSTARS/bin/XSTARS_mac.xlsm"),
        PurePosixPath("XSTARS/Templates/XSTARS_mac.xlsm"),
    }
    missing = sorted(str(path) for path in required if path not in names)
    if missing:
        raise BuildError(
            f"payload archive {archive} is missing entries: {', '.join(missing)}"
        )


def list_component_payload_paths(payload: Path) -> list[PurePosixPath]:
    """Read path names from a gzip-compressed POSIX odc cpio payload."""
    paths = []
    try:
        with gzip.open(payload, "rb") as archive:
            while True:
                header = archive.read(76)
                if not header:
                    raise BuildError(
                        f"component payload has no cpio trailer: {payload}"
                    )
                if len(header) != 76 or header[:6] != b"070707":
                    raise BuildError(
                        f"component payload is not POSIX odc cpio: {payload}"
                    )
                try:
                    name_size = int(header[59:65], 8)
                    file_size = int(header[65:76], 8)
                except ValueError as exc:
                    raise BuildError(
                        f"component payload has an invalid cpio header: {payload}"
                    ) from exc
                if name_size <= 0:
                    raise BuildError(
                        f"component payload has an invalid cpio path size: {payload}"
                    )
                encoded_name = archive.read(name_size)
                if len(encoded_name) != name_size or not encoded_name.endswith(b"\0"):
                    raise BuildError(
                        f"component payload has a truncated path: {payload}"
                    )
                name = encoded_name[:-1].decode("utf-8", errors="surrogateescape")
                if name == "TRAILER!!!":
                    return paths
                paths.append(PurePosixPath(name))
                remaining = file_size
                while remaining:
                    chunk = archive.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise BuildError(
                            f"component payload has truncated file data: {payload}"
                        )
                    remaining -= len(chunk)
    except (OSError, EOFError) as exc:
        raise BuildError(f"cannot inspect component payload {payload}: {exc}") from exc


def validate_component_payload(payload: Path) -> None:
    """Reject AppleDouble/Finder entries inside a component's cpio Payload."""
    paths = list_component_payload_paths(payload)
    forbidden = [
        str(path)
        for path in paths
        if any(part == ".DS_Store" or part.startswith("._") for part in path.parts)
    ]
    if forbidden:
        raise BuildError(
            "component payload contains forbidden macOS metadata: "
            + ", ".join(forbidden[:5])
        )
    required = PurePosixPath("Library/Application Support/XSTARS/XSTARS-payload.tar.gz")
    if required not in paths:
        raise BuildError(f"component payload is missing {required}: {payload}")


def create_payload_archive(
    install_tree: Path,
    component_root: Path,
    *,
    runner: CommandRunner = default_command_runner,
) -> Path:
    """Store the install tree as one metadata-free component payload file."""
    archive = (
        component_root
        / "Library"
        / "Application Support"
        / "XSTARS"
        / PAYLOAD_ARCHIVE_NAME
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    _run_checked(
        payload_tar_command(install_tree, archive),
        runner,
        "payload archive creation",
    )
    if not archive.is_file():
        raise BuildError(f"payload archive command did not create {archive}")
    validate_payload_archive(archive)
    scan_payload_tree(component_root)
    return archive


def assemble_payload(
    staging_dir: Path,
    work_dir: Path,
    *,
    uninstall_script: Path | None = None,
    runner: CommandRunner = default_command_runner,
) -> PayloadLayout:
    """Assemble and archive the user-domain payload under a work directory."""
    install_tree_root = work_dir / "install-tree"
    install_tree = assemble_install_tree(
        staging_dir,
        install_tree_root,
        uninstall_script=uninstall_script,
    )
    component_root = work_dir / "component-root"
    if component_root.exists():
        _rmtree(component_root)
    archive = create_payload_archive(
        install_tree,
        component_root,
        runner=runner,
    )
    return PayloadLayout(
        install_tree=install_tree,
        component_root=component_root,
        archive=archive,
    )


def render_distribution(
    template: Path,
    destination: Path,
    version: str,
) -> Path:
    """Render the product distribution template with the canonical version."""
    try:
        source = template.read_text(encoding="utf-8")
    except OSError as exc:
        raise BuildError(
            f"cannot read distribution template {template}: {exc}"
        ) from exc
    if "__VERSION__" not in source:
        raise BuildError(
            f"distribution template does not contain __VERSION__: {template}"
        )
    rendered = source.replace("__VERSION__", version)
    if "__VERSION__" in rendered:
        raise BuildError(f"distribution version replacement failed: {template}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.write_text(rendered, encoding="utf-8")
    except OSError as exc:
        raise BuildError(f"cannot write distribution {destination}: {exc}") from exc
    return destination


def pkgbuild_command(
    component_root: Path,
    component_package: Path,
    version: str,
    *,
    scripts_dir: Path | None = None,
) -> list[str]:
    """Return the unsigned user-domain component-package command."""
    command = [
        "pkgbuild",
        "--root",
        str(component_root),
        "--identifier",
        PACKAGE_IDENTIFIER,
        "--version",
        version,
        "--install-location",
        USER_INSTALL_LOCATION,
    ]
    if scripts_dir is not None:
        command.extend(("--scripts", str(scripts_dir)))
    command.append(str(component_package))
    return command


def productbuild_command(
    distribution: Path,
    package_path: Path,
    final_package: Path,
) -> list[str]:
    """Return the unsigned product archive command."""
    return [
        "productbuild",
        "--distribution",
        str(distribution),
        "--package-path",
        str(package_path),
        str(final_package),
    ]


def render_xlwings_conf(existing_conf: str = "") -> str:
    """Update only INTERPRETER_MAC while preserving all unknown config lines."""
    rendered_lines = []
    interpreter_written = False
    for line in existing_conf.splitlines():
        if INTERPRETER_MAC_PATTERN.match(line):
            if not interpreter_written:
                rendered_lines.append(XLWINGS_INTERPRETER_LINE)
                interpreter_written = True
            continue
        rendered_lines.append(line)
    if not interpreter_written:
        rendered_lines.append(XLWINGS_INTERPRETER_LINE)
    return "\n".join(rendered_lines) + "\n"


def stage_package_scripts(work_dir: Path, source: Path | None) -> Path | None:
    """Stage postinstall and its generated xlwings configuration input."""
    if source is None or not source.is_file():
        return None
    scripts_dir = work_dir / "scripts"
    destination = scripts_dir / "postinstall"
    try:
        scripts_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        destination.chmod(destination.stat().st_mode | 0o111)
        (scripts_dir / XLWINGS_CONF_NAME).write_text(
            render_xlwings_conf(),
            encoding="utf-8",
        )
    except OSError as exc:
        raise BuildError(f"cannot stage package scripts from {source}: {exc}") from exc
    return scripts_dir


def sanitize_component_payload(
    payload: Path,
    work_dir: Path,
    *,
    runner: CommandRunner = default_command_runner,
) -> None:
    """Repack a component cpio Payload without AppleDouble or Finder entries."""
    extracted = work_dir / "payload-expanded"
    cleaned = work_dir / "Payload-clean"
    if extracted.exists():
        _rmtree(extracted)
    cleaned.unlink(missing_ok=True)
    extracted.mkdir(parents=True)

    extract_command = [
        "/usr/bin/env",
        "COPYFILE_DISABLE=1",
        "/usr/bin/tar",
        "--no-xattrs",
        "--no-mac-metadata",
        "-xzf",
        str(payload),
        "-C",
        str(extracted),
    ]
    _run_checked(extract_command, runner, "component payload expansion")
    for metadata in find_macos_metadata(extracted):
        if metadata.is_dir() and not metadata.is_symlink():
            _rmtree(metadata)
        else:
            metadata.unlink()

    create_command = [
        "/usr/bin/env",
        "COPYFILE_DISABLE=1",
        "/usr/bin/tar",
        "--no-xattrs",
        "--no-mac-metadata",
        "--format",
        "odc",
        "-czf",
        str(cleaned),
        "-C",
        str(extracted),
        ".",
    ]
    _run_checked(create_command, runner, "component payload metadata cleanup")
    if not cleaned.is_file():
        raise BuildError(f"payload cleanup did not create {cleaned}")
    validate_component_payload(cleaned)
    try:
        cleaned.replace(payload)
    except OSError as exc:
        raise BuildError(f"cannot replace component payload {payload}: {exc}") from exc
    _rmtree(extracted)


def sanitize_component_package(
    component_package: Path,
    work_dir: Path,
    *,
    runner: CommandRunner = default_command_runner,
) -> None:
    """Remove AppleDouble from both the package envelope and its cpio Payload."""
    expanded = work_dir / "component-expanded"
    verification = work_dir / "component-verification"
    cleaned_package = work_dir / "XSTARS-component-clean.pkg"
    for path in (expanded, verification):
        if path.exists():
            _rmtree(path)
    cleaned_package.unlink(missing_ok=True)

    _run_checked(
        ["pkgutil", "--expand", str(component_package), str(expanded)],
        runner,
        "component package expansion",
    )
    if not expanded.is_dir():
        raise BuildError(f"pkgutil did not expand component package to {expanded}")
    for metadata in find_macos_metadata(expanded):
        if metadata.is_dir() and not metadata.is_symlink():
            _rmtree(metadata)
        else:
            metadata.unlink()
    sanitize_component_payload(expanded / "Payload", work_dir, runner=runner)

    _run_checked(
        ["pkgutil", "--flatten", str(expanded), str(cleaned_package)],
        runner,
        "component package metadata cleanup",
    )
    if not cleaned_package.is_file():
        raise BuildError(f"pkgutil did not create cleaned package {cleaned_package}")
    try:
        cleaned_package.replace(component_package)
    except OSError as exc:
        raise BuildError(
            f"cannot replace component package with metadata-free package: {exc}"
        ) from exc

    _run_checked(
        ["pkgutil", "--expand", str(component_package), str(verification)],
        runner,
        "cleaned component package verification",
    )
    forbidden = find_macos_metadata(verification)
    if forbidden:
        raise BuildError(
            "component package contains forbidden macOS metadata after cleanup: "
            + ", ".join(str(path) for path in forbidden[:5])
        )
    validate_component_payload(verification / "Payload")
    _rmtree(expanded)
    _rmtree(verification)


def assemble_package(
    staging_dir: Path,
    work_dir: Path,
    output_dir: Path,
    version: str,
    *,
    distribution_template: Path = DISTRIBUTION_TEMPLATE,
    postinstall_script: Path | None = None,
    uninstall_script: Path | None = None,
    runner: CommandRunner = default_command_runner,
) -> PackageLayout:
    """Assemble payload and invoke the one-way unsigned package toolchain."""
    payload = assemble_payload(
        staging_dir,
        work_dir,
        uninstall_script=uninstall_script,
        runner=runner,
    )
    component_package = work_dir / COMPONENT_PACKAGE_NAME
    scripts_dir = stage_package_scripts(work_dir, postinstall_script)
    _run_checked(
        pkgbuild_command(
            payload.component_root,
            component_package,
            version,
            scripts_dir=scripts_dir,
        ),
        runner,
        "component package build",
    )
    if not component_package.is_file():
        raise BuildError(f"pkgbuild did not create {component_package}")
    if scripts_dir is not None:
        sanitize_component_package(
            component_package,
            work_dir,
            runner=runner,
        )

    distribution = render_distribution(
        distribution_template,
        work_dir / "distribution.xml",
        version,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    final_package = output_dir / f"XSTARS_v{version}_macOS_AppleSilicon_Excel_Setup.pkg"
    final_package.unlink(missing_ok=True)
    _run_checked(
        productbuild_command(distribution, work_dir, final_package),
        runner,
        "product package build",
    )
    if not final_package.is_file():
        raise BuildError(f"productbuild did not create {final_package}")
    return PackageLayout(
        component_package=component_package,
        distribution=distribution,
        final_package=final_package,
        payload=payload,
    )


def build_package(
    staging_dir: Path,
    version: str,
    *,
    output_dir: Path = OUTPUT_DIR,
    runner: CommandRunner = default_command_runner,
) -> Path:
    """Build a final package while keeping only the requested output."""
    staging_layout(staging_dir)
    validate_staging_manifest(
        staging_dir,
        xstars_version=version,
        lock_file=LOCK_FILE,
    )
    with TemporaryDirectory(prefix="xstars-pkg-") as temporary:
        layout = assemble_package(
            staging_dir,
            Path(temporary),
            output_dir,
            version,
            postinstall_script=POSTINSTALL_SCRIPT,
            uninstall_script=SCRIPT_DIR / "uninstall.sh",
            runner=runner,
        )
        print(f"Unsigned package ready: {layout.final_package}")
        return layout.final_package


def build_parser() -> argparse.ArgumentParser:
    """Build the installer command-line contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--prepare-runtime",
        action="store_true",
        help="download and assemble the relocatable Python runtime staging tree",
    )
    action.add_argument(
        "--build-pkg",
        action="store_true",
        help="build the unsigned user-domain package from prepared staging",
    )
    action.add_argument(
        "--version",
        action="store_true",
        help="print the version from pyproject.toml and exit",
    )
    action.add_argument(
        "--print-xlwings-requirement",
        action="store_true",
        dest="print_xlwings_requirement",
        help="print the xlwings pin derived from the packaged workbook and exit",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=DEFAULT_STAGING_DIR,
        help=f"staging directory (default: {DEFAULT_STAGING_DIR})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the fail-closed installer build CLI."""
    args = build_parser().parse_args(argv)
    if "XSTARS_SIGN" in os.environ:
        print(
            "XSTARS_SIGN is ignored: this installer is intentionally unsigned.",
            file=sys.stderr,
        )

    try:
        if args.print_xlwings_requirement:
            print(pinned_xlwings_requirement())
            return 0
        version = read_project_version(PROJECT_FILE)
        if args.version:
            print(version)
            return 0
        if args.prepare_runtime:
            print(f"Preparing XSTARS {version} runtime in {args.staging_dir}")
            layout = prepare_runtime(
                args.staging_dir,
                lock_file=LOCK_FILE,
                repo_root=REPO_ROOT,
                assets_dir=ASSETS_DIR,
            )
            print(f"Runtime staging ready: {layout.root}")
            return 0
        if args.build_pkg:
            print(f"Building unsigned XSTARS {version} package")
            build_package(args.staging_dir, version)
            return 0
        raise BuildError("no build action selected")
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
