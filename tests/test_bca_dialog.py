"""The BCA tool's windows (1.8): confirm a protocol, edit it, manage all of them."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")

from xstars import protocol_file  # noqa: E402
from xstars.tools import protocol_dialog, protocols_dialog  # noqa: E402
from xstars.tools.bca_dialog import MANAGE, BCADialog  # noqa: E402
from xstars.tools.protein_loading import LoadingProtocol  # noqa: E402
from xstars.tools.protocol_dialog import TARGET_LABELS, SaveProtocolDialog  # noqa: E402
from xstars.tools.protocols_dialog import ProtocolsDialog  # noqa: E402

BUILTIN = protocol_file.BUILTIN_NAME


def _protocol(name, **settings):
    return protocol_file.ProtocolFile("bca-loading", name, LoadingProtocol(**settings))


@pytest.fixture
def messages(monkeypatch):
    """Records message boxes; questions are answered with messages.answer."""
    class Messages(list):
        answer = True

    seen = Messages()
    for module in (protocol_dialog, protocols_dialog):
        for kind in ("showerror", "showinfo", "askyesno"):
            monkeypatch.setattr(
                module.messagebox, kind,
                lambda title, text, _kind=kind, **_kw: (seen.append((_kind, text)), seen.answer)[1],
            )
    return seen


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol_file, "PROTOCOL_DIR", tmp_path / "protocols")
    monkeypatch.setattr(protocol_file, "LAST_PATH", tmp_path / "last.json")
    protocol_file.keep(replace(
        _protocol("Lab 3", final_concentration=1.5, fit_method="linear"), author="Lab 3"))
    protocol_file.remember("Lab 3", True)
    try:
        made = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    yield made
    try:
        made.destroy()
    except tk.TclError:
        pass


@pytest.fixture
def dialog(root, messages):
    conc = np.array([0, 0.25, 0.5, 1.0])
    made = BCADialog(conc, 0.1 + 0.8 * conc, ["0", "0.25", "0.5", "1"], {"0": 2})
    made._root = root
    made._build_ui()
    return made


def _choose(dialog, name):
    dialog._protocol_var.set(name)
    dialog._on_protocol()


# -- the BCA window -------------------------------------------------------------


def test_last_protocol_is_chosen_and_summed_up(dialog):
    assert dialog._protocol_var.get() == "Lab 3"
    assert list(dialog._protocol_combo.cget("values")) == [BUILTIN, "Lab 3", MANAGE]
    assert "100 µL at 1.5 µg/µL" in dialog._summary.cget("text")
    assert "Linear" in dialog._curve.cget("text")  # the protocol's curve
    assert dialog._plot.find_all()
    dialog._on_ok()
    assert dialog.result.loading.name == "Lab 3"
    assert dialog.result.fit_result.method == "linear"


def test_an_imported_protocol_is_used_like_the_built_in_one(dialog):
    _choose(dialog, BUILTIN)
    assert dialog.current().settings == LoadingProtocol()
    _choose(dialog, "Lab 3")
    assert dialog.current().settings.final_concentration == 1.5
    assert dialog._fit_result.method == "linear"


def test_ok_without_a_curve_is_refused(dialog, messages):
    dialog._fit_result = None
    dialog._on_ok()
    assert dialog.result is None and messages[0][0] == "showerror"


# -- Edit… ----------------------------------------------------------------------


def test_edited_settings_are_used_once_and_say_so(dialog):
    dialog._on_edit()
    dialog._editor.form._vars["final_concentration"].set("1")
    dialog._editor._on_use()
    assert dialog._protocol_var.get() == "Lab 3 (changed)"
    assert "not saved" in dialog._status.cget("text")
    dialog._on_edit()  # goes on from the edited settings
    assert dialog._editor.form.read_settings().final_concentration == 1.0
    dialog._editor._close()
    dialog._on_ok()
    used = dialog.result.loading
    assert used.name == "Lab 3 (changed)" and used.settings.final_concentration == 1.0
    assert used.code() != protocol_file.saved()[0].code()
    assert protocol_file.saved()[0].settings.final_concentration == 1.5
    assert protocol_file.last()[0] == "Lab 3"


def test_cancel_or_no_change_leaves_the_protocol(dialog):
    dialog._on_edit()
    dialog._editor.form._vars["final_concentration"].set("1")
    dialog._editor._close()
    assert dialog.current() is dialog._protocols["Lab 3"]
    protocol_file.keep(_protocol("Precise", dilution_factor=5.123456789))
    dialog._load_protocols("Precise")
    dialog._on_edit()
    dialog._editor._on_use()  # precise numbers open and read back unchanged
    assert dialog.current() is dialog._protocols["Precise"]


def test_choosing_another_protocol_drops_the_edits(dialog):
    dialog._use_settings(LoadingProtocol(total_volume=50))
    _choose(dialog, BUILTIN)
    assert dialog.current().name == BUILTIN
    assert dialog.current().settings.total_volume == 100


def test_invalid_field_is_shown_and_not_used(dialog, messages):
    dialog._on_edit()
    editor = dialog._editor
    editor.form._vars["dilution_factor"].set("abc")
    assert "enter a number" in editor._status.cget("text")
    editor._on_use()
    assert messages[0][0] == "showerror" and editor.window.winfo_exists()
    assert dialog.current() is dialog._protocols["Lab 3"]


def test_mass_target_switches_fields(dialog):
    dialog._on_edit()
    form = dialog._editor.form
    form._vars["target"].set(TARGET_LABELS["mass"])
    assert form.cells["mass_per_lane"].winfo_manager() == "grid"
    assert form.cells["total_volume"].winfo_manager() == ""
    assert set(form.cells) == {name for name, _label, _kind in protocol_dialog.FIELDS}


def test_save_as_new_protocol_is_chosen(dialog):
    _choose(dialog, BUILTIN)
    dialog._on_edit()
    dialog._editor.form._vars["diluent_name"].set("RIPA")
    dialog._editor._saved(_protocol("Mine", diluent_name="RIPA"))
    assert dialog._protocol_var.get() == "Mine"
    assert dialog.current().settings.diluent_name == "RIPA"
    assert not dialog._editor.window.winfo_exists()


def test_saving_asks_before_replacing_and_guards_the_built_in_name(root, messages):
    kept = []
    save = SaveProtocolDialog(root, LoadingProtocol(), name=BUILTIN, on_save=kept.append)
    save._on_save()
    assert messages[-1][0] == "showerror" and not kept
    save._vars["name"].set("Lab 3")
    messages.answer = False
    save._on_save()
    assert messages[-1][0] == "askyesno" and not kept
    messages.answer = True
    save._on_save()
    assert [p.name for p in kept] == ["Lab 3"]


def test_changed_protocol_keeps_license_and_suffix_on_long_names(dialog):
    dialog._keep(replace(_protocol("L" * 80), license="CC-BY-4.0"))
    dialog._use_settings(LoadingProtocol(total_volume=50))
    changed = dialog.current()
    assert changed.name.endswith(" (changed)") and len(changed.name) <= 80
    assert changed.license == "CC-BY-4.0"


def test_settings_scroll_on_a_short_screen(dialog, monkeypatch):
    dialog._on_edit()
    editor = dialog._editor
    monkeypatch.setattr(editor.window, "winfo_screenheight", lambda: 380)
    editor._fit_settings()
    assert int(editor._canvas.cget("height")) < editor.form.frame.winfo_reqheight()
    assert editor._scroll.winfo_manager() == "pack"


# -- the Protocols window ---------------------------------------------------------


def test_manage_opens_from_the_list_and_an_import_is_chosen(dialog, tmp_path):
    path = protocol_file.write(_protocol("Lab 7", buffer_strength=4), tmp_path / "lab7.json")
    _choose(dialog, MANAGE)
    assert dialog._protocol_var.get() == "Lab 3"  # not "Manage protocols…"
    manager = dialog._manager
    assert manager.selected().name == "Lab 3"
    manager.import_file(path)
    assert manager.selected().name == "Lab 7"
    manager._on_done()
    assert dialog._protocol_var.get() == "Lab 7"
    assert dialog.current().settings.buffer_strength == 4


@pytest.mark.parametrize("name", ["Other", BUILTIN])
def test_importing_a_protocol_that_is_already_here_chooses_it(dialog, messages, tmp_path, name):
    protocol_file.keep(_protocol("Other", total_volume=60))
    there = next(p for p in protocol_file.available() if p.name == name)
    path = protocol_file.write(there, tmp_path / "again.json")
    dialog._on_manage()
    dialog._manager.import_file(path)
    assert messages[-1][0] == "showinfo"
    dialog._manager._on_done()
    assert dialog._protocol_var.get() == name


def test_closing_the_manager_keeps_edits_of_the_same_protocol(dialog):
    dialog._use_settings(LoadingProtocol(total_volume=50))
    dialog._on_manage()
    dialog._manager._on_done()
    assert dialog.current().settings.total_volume == 50


def test_looking_copying_and_deleting_keep_the_choice_and_edits(dialog):
    protocol_file.keep(_protocol("Other"))
    dialog._use_settings(LoadingProtocol(total_volume=50))
    dialog._on_manage()
    manager = dialog._manager
    _select(manager, BUILTIN)
    manager._on_duplicate()
    _select(manager, "Other")
    manager._on_delete()
    assert manager.selected().name == "Lab 3"
    _select(manager, BUILTIN)
    manager._on_done()
    assert dialog.current().name == "Lab 3 (changed)"
    assert dialog.current().settings.total_volume == 50


def test_deleting_the_chosen_protocol_falls_back_to_the_built_in(dialog):
    dialog._on_manage()
    dialog._manager._on_delete()
    dialog._manager._on_done()
    assert dialog._protocol_var.get() == BUILTIN
    assert protocol_file.saved() == []


@pytest.fixture
def manager(root, messages):
    return ProtocolsDialog(root)


def _select(manager, name):
    item = next(i for i, p in manager._items.items() if p.name == name)
    manager._tree.selection_set(item)
    manager._on_select()


def test_manager_lists_kinds_and_protects_the_built_in(manager):
    groups = [manager._tree.item(i, "text") for i in manager._tree.get_children()]
    assert groups == ["BCA loading"]
    _select(manager, BUILTIN)
    assert str(manager.buttons["Delete"].cget("state")) == "disabled"
    manager._on_delete()
    _select(manager, "Lab 3")
    assert str(manager.buttons["Delete"].cget("state")) == "normal"
    assert {p.name for p in protocol_file.available()} == {BUILTIN, "Lab 3"}


def test_community_button_opens_the_shared_protocols(manager, monkeypatch):
    opened = []
    monkeypatch.setattr(protocols_dialog.webbrowser, "open", opened.append)
    manager.buttons["Community protocols…"].invoke()
    assert opened == ["https://github.com/Frankkk1912/xstars-community"]


def test_duplicate_gets_a_free_name(manager):
    _select(manager, BUILTIN)
    manager._on_duplicate()
    assert manager.selected().name == BUILTIN + " copy"
    assert manager.selected().author == ""
    _select(manager, BUILTIN)
    manager._on_duplicate()
    assert manager.selected().name == BUILTIN + " copy (2)"
    assert manager.selected().code() == protocol_file.builtin()[0].code()


def test_edit_changes_a_saved_protocol_in_place(manager):
    _select(manager, "Lab 3")
    manager.buttons["Edit…"].invoke()
    editor = manager._editor
    assert list(editor.buttons) == ["Save", "Save as new protocol…", "Cancel"]
    editor.form._vars["final_concentration"].set("2.5")
    editor.buttons["Save"].invoke()
    kept, = protocol_file.saved()
    assert (kept.name, kept.author, kept.settings.final_concentration) == ("Lab 3", "Lab 3", 2.5)
    assert kept.settings.fit_method == "linear"
    assert manager.selected().name == "Lab 3" and "2.5" in manager._details.get("1.0", "end")
    assert not editor.window.winfo_exists()


def test_edit_never_changes_the_built_in(manager):
    _select(manager, BUILTIN)
    manager._on_edit()
    editor = manager._editor
    assert list(editor.buttons) == ["Save as new protocol…", "Cancel"]
    assert "stays as it is" in editor._status.cget("text")
    editor._saved(_protocol("Mine", total_volume=60))
    assert manager.selected().name == "Mine"
    assert protocol_file.available()[0].settings == LoadingProtocol()


def test_edit_refuses_a_wrong_number_and_cancel_changes_nothing(manager, messages):
    _select(manager, "Lab 3")
    manager._on_edit()
    editor = manager._editor
    editor.form._vars["final_concentration"].set("abc")
    editor.buttons["Save"].invoke()
    assert messages[-1][0] == "showerror" and editor.window.winfo_exists()
    editor.buttons["Cancel"].invoke()
    assert protocol_file.saved()[0].settings.final_concentration == 1.5


def test_the_bca_window_follows_edits_made_in_the_manager(dialog):
    dialog._on_manage()
    dialog._manager._on_edit()
    dialog._manager._editor.form._vars["final_concentration"].set("2.5")
    dialog._manager._editor.buttons["Save"].invoke()
    dialog._manager._on_done()
    assert dialog.current().name == "Lab 3"
    assert dialog.current().settings.final_concentration == 2.5
    dialog._on_manage()
    _select(dialog._manager, BUILTIN)
    dialog._manager._on_edit()
    dialog._manager._editor._saved(_protocol("Mine"))
    dialog._manager._on_done()
    assert dialog._protocol_var.get() == "Mine"  # made to be used, like an import


def test_delete_asks_first(manager, messages):
    _select(manager, "Lab 3")
    messages.answer = False
    manager._on_delete()
    assert protocol_file.saved()
    messages.answer = True
    manager._on_delete()
    assert protocol_file.saved() == []


def test_import_shows_the_protocol_and_can_be_declined(manager, messages, tmp_path):
    path = protocol_file.write(_protocol("Lab 3", total_volume=60), tmp_path / "x.json")
    messages.answer = False
    manager.import_file(path)
    kind, text = messages[-1]
    assert kind == "askyesno" and "60 µL" in text and "replaces" in text
    assert protocol_file.saved()[0].settings.total_volume == 100
    messages.answer = True
    manager.import_file(path)
    assert protocol_file.saved()[0].settings.total_volume == 60


def test_import_never_replaces_the_built_in(manager, messages, tmp_path):
    same = protocol_file.write(protocol_file.builtin()[0], tmp_path / "same.json")
    manager.import_file(same)
    assert messages[-1][0] == "showinfo"
    other = protocol_file.write(_protocol(BUILTIN, total_volume=60), tmp_path / "other.json")
    manager.import_file(other)
    assert manager.selected().name == BUILTIN + " (2)"
    assert protocol_file.available()[0].settings == LoadingProtocol()


def test_import_refuses_a_broken_file(manager, messages, tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{}", encoding="utf-8")
    manager.import_file(path)
    assert messages[-1][0] == "showerror"
    assert len(protocol_file.saved()) == 1
