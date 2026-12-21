"""The BCA tool's window (1.8): protocol choice, settings and the result."""

from __future__ import annotations

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")

from xstars import protocol_file  # noqa: E402
from xstars.tools.bca_dialog import BCADialog  # noqa: E402
from xstars.tools.protein_loading import LoadingProtocol  # noqa: E402
from xstars.tools.protocol_dialog import TARGET_LABELS  # noqa: E402


@pytest.fixture
def dialog(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol_file, "PROTOCOL_DIR", tmp_path / "protocols")
    monkeypatch.setattr(protocol_file, "LAST_PATH", tmp_path / "last.json")
    protocol_file.keep(protocol_file.ProtocolFile(
        "bca-loading", "Lab 3", LoadingProtocol(final_concentration=1.5, fit_method="linear"),
        author="Lab 3",
    ))
    protocol_file.remember("Lab 3", True)
    conc = np.array([0, 0.25, 0.5, 1.0])
    made = BCADialog(conc, 0.1 + 0.8 * conc, ["0", "0.25", "0.5", "1"], {"0": 2})
    try:
        made._root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    made._build_ui()
    yield made
    try:
        made._root.destroy()
    except tk.TclError:
        pass


def test_last_protocol_is_chosen_and_fills_the_settings(dialog):
    assert dialog._protocol_var.get() == "Lab 3"
    assert protocol_file.BUILTIN_NAME in dialog._protocol_combo.cget("values")
    assert dialog._form.read_settings().final_concentration == 1.5
    assert dialog._fit_result.method == "linear"  # the protocol's curve
    dialog._on_ok()
    assert dialog.result.loading.name == "Lab 3"
    assert dialog.result.fit_result.method == "linear"


def test_changed_settings_are_used_and_say_so(dialog):
    dialog._form._vars["final_concentration"].set("1")
    assert "Changed" in dialog._status.cget("text")
    dialog._on_ok()
    used = dialog.result.loading
    assert used.name == "Lab 3 (changed)"
    assert used.settings.final_concentration == 1.0
    assert used.code() != protocol_file.saved()[0].code()


def test_invalid_field_is_shown_and_blocks_ok(dialog, monkeypatch):
    errors = []
    monkeypatch.setattr("xstars.tools.bca_dialog.messagebox.showerror",
                        lambda *args, **kwargs: errors.append(args))
    dialog._form._vars["dilution_factor"].set("abc")
    assert "enter a number" in dialog._status.cget("text")
    dialog._on_ok()
    assert dialog.result is None and errors


def test_mass_target_switches_fields(dialog):
    dialog._form._vars["target"].set(TARGET_LABELS["mass"])
    assert str(dialog._form.widgets["mass_per_lane"].cget("state")) == "normal"
    assert str(dialog._form.widgets["total_volume"].cget("state")) == "disabled"


def test_choosing_another_protocol_and_keeping_one(dialog):
    dialog._protocol_var.set(protocol_file.BUILTIN_NAME)
    dialog._on_protocol()
    assert dialog._form.read_settings() == LoadingProtocol()
    mine = protocol_file.ProtocolFile("bca-loading", "Mine", LoadingProtocol(diluent_name="RIPA"))
    dialog._keep(mine)
    assert dialog._protocol_var.get() == "Mine"
    assert dialog._form.read_settings().diluent_name == "RIPA"


def test_precise_numbers_open_unchanged(dialog):
    precise = protocol_file.ProtocolFile(
        "bca-loading", "Precise", LoadingProtocol(dilution_factor=5.123456789),
        license="CC-BY-4.0",
    )
    dialog._keep(precise)
    assert dialog.current() is dialog._selected()  # nothing counts as changed


def test_changed_protocol_keeps_license_and_suffix_on_long_names(dialog):
    long_one = protocol_file.ProtocolFile(
        "bca-loading", "L" * 80, LoadingProtocol(), license="CC-BY-4.0",
    )
    dialog._keep(long_one)
    dialog._form._vars["total_volume"].set("50")
    changed = dialog.current()
    assert changed.name.endswith(" (changed)") and len(changed.name) <= 80
    assert changed.license == "CC-BY-4.0"


def test_settings_scroll_on_a_short_screen(dialog, monkeypatch):
    monkeypatch.setattr(dialog._root, "winfo_screenheight", lambda: 500)
    dialog._fit_settings()
    assert int(dialog._canvas.cget("height")) < dialog._form.frame.winfo_reqheight()
    assert dialog._scroll.winfo_manager() == "pack"
