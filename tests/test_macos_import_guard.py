"""The bundled macOS runtime must not list other apps' folders on import."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from xstars import _macos_import_guard as guard

INSTALLER = Path(__file__).resolve().parents[1] / "installer" / "mac"


def _build_script_constant(name: str) -> str:
    """Read a string constant from build_pkg.py without importing it.

    The build script needs installer-only packages (defusedxml, oletools) that
    the plain test jobs don't install.
    """
    tree = ast.parse((INSTALLER / "build_pkg.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in build_pkg.py")


def test_build_script_writes_the_same_pth_as_the_module():
    assert _build_script_constant("IMPORT_GUARD_PTH_NAME") == guard.PTH_NAME
    assert _build_script_constant("IMPORT_GUARD_PTH_LINE") == guard.PTH_LINE
    assert guard.PTH_LINE.startswith("import ")  # site.py only runs lines that do
    assert guard.PTH_LINE.count("\n") == 1


def _p(*parts: str) -> str:
    """A path in this OS's spelling (the guard runs on macOS; CI also runs Windows)."""
    return os.path.join(os.sep, *parts)


HOME = _p("Users", "frank")
OFFICE = os.path.join(
    HOME, "Library", "Group Containers", "UBF8T346G9.Office",
    "User Content.localized", "Startup.localized", "Excel",
)


def test_protected_paths():
    roots = guard.protected_roots(HOME)
    lib = os.path.join(HOME, "Library")
    assert guard.is_protected(OFFICE, roots)
    assert guard.is_protected(os.path.join(OFFICE, "XSTARS.zip"), roots)
    assert guard.is_protected(os.path.join(lib, "Containers", "com.microsoft.Excel", "Data"), roots)
    assert guard.is_protected(os.path.join(HOME, "library", "group containers", "x"), roots)
    assert guard.is_protected(os.path.join(lib, "Group Containers"), roots)
    for path in (
        os.sep,
        _p("Book1.zip"),
        "",
        os.path.join(HOME, "Documents", "data"),
        os.path.join(lib, "Group Containers Old", "x"),
        os.path.join(lib, "Application Support", "XSTARS", "python", "lib", "python3.12"),
        _p("Users", "other", "Library", "Group Containers", "x"),
    ):
        assert not guard.is_protected(path, roots), path
    assert not guard.is_protected(None, roots)
    assert not guard.is_protected(os.fsencode(os.path.join(lib, "Containers", "x")), roots)


def test_install_is_macos_only_and_idempotent(monkeypatch):
    monkeypatch.setattr(sys, "path_hooks", list(sys.path_hooks))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    before = list(sys.path_hooks)
    assert guard.install(platform="win32") is False
    assert sys.path_hooks == before
    assert guard.install(platform="darwin", home=HOME) is True
    assert guard.install(platform="darwin", home=HOME) is True
    assert len(sys.path_hooks) == len(before) + 1
    hook = sys.path_hooks[0]
    finder = hook(OFFICE)
    assert finder.find_spec("xstars") is None
    try:
        hook(_p("usr", "lib", "python3"))
    except ImportError:
        pass
    else:  # pragma: no cover
        raise AssertionError("ordinary folders must go to the next hook")


def test_runtime_never_lists_the_office_folder(tmp_path):
    """End to end, as xlwings runs it: sys.path gets the add-in folder, then import.

    The add-in folder holds a module that would shadow a real one; with the guard
    the import must come from the normal path and the folder must not be listed.
    """
    home = tmp_path / "home"
    office = home / "Library" / "Group Containers" / "UBF8T346G9.Office" / "Startup" / "Excel"
    office.mkdir(parents=True)
    (office / "json.py").write_text("raise SystemExit('imported from the Office folder')\n")
    (office / "only_here.py").write_text("VALUE = 1\n")
    script = textwrap.dedent(
        f"""
        import os, sys
        listed = []
        real_listdir = os.listdir
        def spy(path='.'):
            listed.append(os.fspath(path))
            return real_listdir(path)
        os.listdir = spy
        import xstars._macos_import_guard as g
        assert g.install(platform="darwin", home={str(home)!r})
        sys.path[0:0] = [{str(office)!r}, {str(office / 'XSTARS.zip')!r}, "/", "/Book1.zip"]
        sys.modules.pop("json", None)
        import json, importlib
        assert not json.__file__.startswith({str(home)!r}), json.__file__
        try:
            importlib.import_module("only_here")
        except ImportError:
            pass
        else:
            raise SystemExit("module found in the Office folder")
        assert not any(p.startswith({str(home)!r}) for p in listed), listed
        print("ok")
        """
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    result = subprocess.run(
        [sys.executable, "-B", "-c", script], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert result.stdout.strip() == "ok"


def test_pth_line_runs_at_startup(tmp_path):
    """A site dir with the .pth makes a fresh interpreter load the guard."""
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / guard.PTH_NAME).write_text(
        guard.PTH_LINE.replace(
            "_xstars_guard.install()", "_xstars_guard.install(platform='darwin')"
        )
    )
    repo = Path(__file__).resolve().parents[1]
    script = (
        f"import site, sys; sys.path.insert(0, {str(repo)!r}); site.addsitedir({str(site_dir)!r}); "
        "print(any(type(h).__module__ == 'xstars._macos_import_guard' for h in sys.path_hooks))"
    )
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"


def test_metadata_lookups_never_list_the_office_folder(tmp_path):
    """numpy calls importlib.metadata.distribution() on import; that scans every
    sys.path entry with os.listdir, outside the import system's path hooks."""
    home = tmp_path / "home"
    office = home / "Library" / "Group Containers" / "UBF8T346G9.Office" / "Startup" / "Excel"
    office.mkdir(parents=True)
    (office / "fake-1.0.dist-info").mkdir()
    (office / "fake-1.0.dist-info" / "METADATA").write_text("Name: fake\nVersion: 1.0\n")
    script = textwrap.dedent(
        f"""
        import os, sys
        listed = []
        real_listdir = os.listdir
        def spy(path='.'):
            listed.append(os.fspath(path))
            return real_listdir(path)
        os.listdir = spy
        import xstars._macos_import_guard as g
        assert g.install(platform="darwin", home={str(home)!r})
        assert g.install(platform="darwin", home={str(home)!r})  # idempotent
        sys.path[0:0] = [{str(office)!r}, "/", "/Book1"]
        import importlib.metadata as md
        md.distribution("pytest")  # still found in site-packages
        try:
            md.distribution("fake")
        except md.PackageNotFoundError:
            pass
        else:
            raise SystemExit("distribution found in the Office folder")
        list(md.distributions())
        assert not any(p.startswith({str(home)!r}) for p in listed), listed
        print("ok")
        """
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    result = subprocess.run(
        [sys.executable, "-B", "-c", script], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert result.stdout.strip() == "ok"


def test_metadata_guard_is_off_without_install(tmp_path):
    """Control: without the guard the same lookup does list the folder."""
    home = tmp_path / "home"
    office = home / "Library" / "Group Containers" / "Office"
    office.mkdir(parents=True)
    script = textwrap.dedent(
        f"""
        import os, sys
        listed = []
        real_listdir = os.listdir
        def spy(path='.'):
            listed.append(os.fspath(path))
            return real_listdir(path)
        os.listdir = spy
        sys.path.insert(0, {str(office)!r})
        import importlib.metadata as md
        list(md.distributions())
        print(any(p.startswith({str(home)!r}) for p in listed))
        """
    )
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"
