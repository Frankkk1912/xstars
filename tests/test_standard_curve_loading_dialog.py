"""The Protein Loading section of the Standard Curve window (1.8)."""

from __future__ import annotations

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")

from xstars import protocol_file  # noqa: E402
from xstars.tools.protein_loading import LoadingProtocol  # noqa: E402
from xstars.tools.standard_curve_dialog import StandardCurveDialog  # noqa: E402


@pytest.fixture
def dialog(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol_file, "PROTOCOL_DIR", tmp_path / "protocols")
    monkeypatch.setattr(protocol_file, "LAST_PATH", tmp_path / "last.json")
    protocol_file.keep(
        protocol_file.ProtocolFile("bca-loading", "Lab 3", LoadingProtocol(final_concentration=1.5))
    )
    protocol_file.remember("Lab 3", True)
    conc = np.array([0, 0.25, 0.5, 1.0])
    made = StandardCurveDialog(conc, 0.1 + 0.8 * conc, ["0", "0.25", "0.5", "1"], {})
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


def test_last_choice_is_restored_and_returned(dialog):
    assert dialog._loading_var.get() is True
    assert dialog._protocol_var.get() == "Lab 3"
    assert protocol_file.BUILTIN_NAME in dialog._protocol_combo.cget("values")
    dialog._on_ok()
    assert dialog.result.loading.name == "Lab 3"
    assert dialog.result.loading.settings.final_concentration == 1.5


def test_no_loading_without_back_calculation(dialog, tmp_path):
    dialog._back_calc_var.set(False)
    dialog._sync_loading()
    assert str(dialog._protocol_combo.cget("state")) == "disabled"
    dialog._on_ok()
    assert dialog.result.loading is None
    # the protocol choice is still remembered for next time
    assert protocol_file.last() == ("Lab 3", True)


def test_saving_an_edited_protocol_lists_and_selects_it(dialog):
    mine = protocol_file.ProtocolFile("bca-loading", "Mine", LoadingProtocol(diluent_name="RIPA"))
    dialog._keep(mine)
    assert "Mine" in dialog._protocol_combo.cget("values")
    assert dialog._protocol_var.get() == "Mine"
    assert (protocol_file.PROTOCOL_DIR / protocol_file.file_name("Mine")).is_file()
