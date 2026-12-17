"""The settings window fits the screen and can be resized."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

tk = pytest.importorskip("tkinter")

from xstars import ui_dialog  # noqa: E402


def _root(screen=(1440, 900), req=(600, 500)):
    root = MagicMock()
    root.winfo_screenwidth.return_value = screen[0]
    root.winfo_screenheight.return_value = screen[1]
    root.winfo_reqwidth.return_value = req[0]
    root.winfo_reqheight.return_value = req[1]
    return root


def test_window_gets_the_preferred_size_and_can_be_resized():
    root = _root()
    assert ui_dialog.fit_window_to_screen(root, 640, 780) == (640, 780)
    root.resizable.assert_called_once_with(True, True)
    root.minsize.assert_called_once_with(480, 420)
    root.geometry.assert_called_once()
    assert root.geometry.call_args.args[0].startswith("640x780+")


def test_window_is_never_taller_or_wider_than_the_screen():
    """Small or highly scaled screens: 780 px would run off the bottom."""
    root = _root(screen=(1280, 720), req=(1500, 1000))
    w, h = ui_dialog.fit_window_to_screen(root, 640, 780)
    assert w <= 1280 and h <= 720
    x, y = (int(v) for v in root.geometry.call_args.args[0].split("+")[1:])
    assert x >= 0 and y >= 0


def test_minimum_width_keeps_the_tab_row():
    root = _root()
    ui_dialog.fit_window_to_screen(root, 640, 780, min_width=600)
    root.minsize.assert_called_once_with(600, 420)


def test_real_settings_window_fits_and_resizes():
    try:
        probe = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    probe.destroy()
    dialog = ui_dialog.SettingsDialog(["Control", "Drug"], {"Control": 3, "Drug": 3})
    seen = {}
    real_fit = ui_dialog.fit_window_to_screen

    def fit_then_close(root, *args, **kwargs):
        size = real_fit(root, *args, **kwargs)
        seen["size"] = size
        seen["resizable"] = tuple(bool(v) for v in root.resizable())
        seen["screen"] = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.after(50, root.destroy)
        return size

    with patch.object(ui_dialog, "fit_window_to_screen", fit_then_close):
        try:
            dialog.show()
        except tk.TclError:
            pass
    assert seen["resizable"] == (True, True)
    assert seen["size"][0] <= seen["screen"][0] and seen["size"][1] <= seen["screen"][1]
