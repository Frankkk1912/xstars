"""Store (MSIX) package: Excel registration and the add-in's macros."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

from xstars import store_setup

ROOT = Path(__file__).resolve().parent.parent


def _builder():
    spec = importlib.util.spec_from_file_location("build_msix", ROOT / "installer" / "msix" / "build_msix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Addin:
    def __init__(self, name: str, installed: bool = False) -> None:
        self.Name, self.Installed = name, installed


class _Books:
    def __init__(self, count: int) -> None:
        self.Count, self.closed = count, False

    def Add(self):  # noqa: N802
        return self

    def Close(self, _save):  # noqa: N802
        self.closed = True


class _Addins(list):
    def Add(self, path, copy):  # noqa: N802
        assert copy is False
        self.append(_Addin(path))
        return self[-1]


class _Excel:
    def __init__(self, books: int = 0) -> None:
        self.Workbooks, self.AddIns = _Books(books), _Addins()


@pytest.mark.parametrize("books", [0, 1])
def test_register_turns_the_addin_on_and_closes_only_its_own_workbook(books):
    excel = _Excel(books)
    store_setup.register(excel, Path("XSTARS-Store.xlam"))
    assert excel.AddIns[0].Installed is True
    assert excel.Workbooks.closed is (books == 0)


def test_unregister_leaves_the_regular_addin_alone():
    excel = _Excel()
    excel.AddIns += [_Addin("XSTARS.xlam", True), _Addin(store_setup.ADDIN_NAME, True)]
    assert store_setup.unregister(excel) is True
    assert [addin.Installed for addin in excel.AddIns] == [True, False]


def test_copy_addin_updates_an_older_copy(tmp_path):
    source = tmp_path / "new.xlam"
    source.write_bytes(b"new")
    folder = tmp_path / "addin"
    folder.mkdir()
    (folder / store_setup.ADDIN_NAME).write_bytes(b"old")
    assert store_setup.copy_addin(source, folder).read_bytes() == b"new"


@pytest.mark.skipif(sys.platform == "win32", reason="asks Windows")
def test_not_packaged_elsewhere():
    assert store_setup.is_packaged() is False


def test_store_macros_replace_the_install_path_lookup():
    macros = _builder().store_macros()
    assert macros.count("Function ExePath()") == 1
    assert "InstallPath\")" not in macros
    assert "Sub Auto_Open()" in macros and "Sub RunXSTARS(" in macros


def test_manifest_asks_only_for_full_trust():
    text = _builder().render_manifest("XSTARS.Trial", 'CN="A & B"', "A & B", "1.7.0")
    root = ElementTree.fromstring(text.encode("utf-8"))
    names = [node.get("Name") for node in root.iter() if node.tag.endswith("}Capability")]
    assert names == ["runFullTrust"]
    assert root[0].get("Version") == "1.7.0.0"
