"""Selection state and real ttk refresh regressions for SettingsDialog."""
import gc

import pytest

pytest.importorskip("tkinter")

import tkinter as tk
from contextlib import suppress
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

from xstars.config import (
    WBNormalize,
    AnnotationFormat,
    BarWidth,
    BaseTheme,
    CanvasMode,
    ComparisonMode,
    DataType,
    DoseFigure,
    ExperimentPreset,
    FigureSize,
    FigureStyle,
    GroupedStats,
    JournalPalette,
    JournalPreset,
    PalettePreset,
    PostHoc,
    PrismConfig,
    StatsMethod,
    ViabilityReadout,
    YAxisScale,
)
from xstars.styles import get_palette
from xstars.ui_dialog import (
    SelectionSummary,
    SettingsDialog,
    TransformOnlyDialog,
    selection_banner,
)


def dialog_with_widgets(provider=None) -> Any:
    dialog: Any = SettingsDialog([], {}, request_selection=provider)
    for name in ("summary_label", "selection_button", "notebook", "ok_button",
                 "wb_control_combo", "qpcr_control_combo", "cck8_control_combo",
                 "wb_control_var", "qpcr_control_var", "cck8_control_var",
                 "cck8_blank_combo", "cck8_blank_var", "control_combo", "wb_ref_var",
                 "qpcr_ref_var", "paired_check", "paired_var", "exp_var", "ns_check",
                 "wb_reference_var", "wb_reference_combo",
                 "qpcr_reference_var", "qpcr_reference_combo"):
        setattr(dialog, "_" + name, MagicMock())
    dialog._data_tabs = ["preset", "figure", "theme", "export"]
    dialog._notebook.select.return_value = "preset"
    dialog._exp_var.get.return_value = "None"
    dialog._exp_label_map = {"wb": "Western Blot"}
    dialog._on_preset_change = MagicMock()
    dialog._on_qpcr_ref_toggle = MagicMock()
    return dialog


def test_selected_range_banner_has_group_sizes_and_address():
    assert selection_banner(["Control"], {"Control": 3}, "Data!$A$1:$A$4") == (
        "Control: n=3 · range Data!$A$1:$A$4"
    )


def test_empty_selection_banner_is_english():
    assert selection_banner([], {}, None) == "No data range detected. Please select data."


def test_empty_selection_then_apply_unlocks_and_refreshes_reselection():
    summary = SelectionSummary(["Control", "Treatment"], {"Control": 3}, "Data!A1:B4", True, object())
    dialog = dialog_with_widgets(lambda: summary)
    dialog._set_data_enabled()
    dialog._ok_button.configure.assert_called_with(state="disabled")
    dialog._on_select_data()
    assert dialog.selected_payload is summary.payload
    dialog._ok_button.configure.assert_called_with(state="normal")
    dialog._wb_control_combo.configure.assert_called_with(values=summary.group_names)
    dialog._wb_control_var.set.assert_called_with("Control")
    dialog._wb_ref_var.set.assert_called_with(True)
    dialog._apply_data(SelectionSummary(["New"], {"New": 4}, "Data!C1:C5", False, "new"))
    assert dialog.selected_payload == "new"
    dialog._paired_check.grid_remove.assert_called_once()
    dialog._cck8_blank_combo.configure.assert_called_with(values=["(none)", "New"])


def test_cancel_selection_keeps_empty_and_ok_disabled():
    dialog = dialog_with_widgets(lambda: None)
    dialog._set_data_enabled()
    dialog._on_select_data()
    assert dialog.selected_payload is None
    assert not dialog.group_names
    dialog._ok_button.configure.assert_called_with(state="disabled")
    assert "cancelled" in dialog._summary_label.configure.call_args.kwargs["text"]


def test_invalid_selection_displays_friendly_error_and_can_retry():
    def invalid():
        raise ValueError("Enter an A1-style range")
    dialog = dialog_with_widgets(invalid)
    dialog._root = MagicMock()
    with patch("xstars.ui_dialog.messagebox.showerror") as error:
        dialog._on_select_data()
    assert "A1-style" in error.call_args.args[1]
    assert error.call_args.kwargs["parent"] is dialog._root
    dialog._selection_button.configure.assert_called_with(state="normal")


def test_apply_data_preserves_valid_user_choices_and_reference_flags():
    dialog = dialog_with_widgets()
    dialog.group_names = ["Control", "Drug"]
    for name in ("wb", "qpcr", "cck8"):
        getattr(dialog, f"_{name}_control_var").get.return_value = "Drug"
    dialog._cck8_blank_var.get.return_value = "(none)"
    dialog._control_combo.get.return_value = "Drug"
    dialog._apply_data(SelectionSummary(["Control", "Drug"], {}, "Data!A1:B4", False, None))
    for name in ("wb", "qpcr", "cck8"):
        getattr(dialog, f"_{name}_control_var").set.assert_not_called()
    dialog._cck8_blank_var.set.assert_not_called()
    dialog._control_combo.set.assert_not_called()
    dialog._wb_ref_var.set.assert_not_called()
    dialog._qpcr_ref_var.set.assert_not_called()
    dialog._paired_check.grid.assert_called_once_with()


def test_unexpected_provider_error_uses_same_parented_messagebox():
    def broken():
        raise RuntimeError("host read failed")
    dialog = dialog_with_widgets(broken)
    dialog._root = MagicMock()
    with patch("xstars.ui_dialog.messagebox.showerror") as error:
        dialog._on_select_data()
    error.assert_called_once_with("Invalid Range", "host read failed", parent=dialog._root)
    dialog._selection_button.configure.assert_called_with(state="normal")


@pytest.mark.parametrize("visible_tab", ["preset", "figure", "theme", "export"])
def test_apply_data_reselects_visible_tab_and_flushes_idle_redraw(visible_tab):
    dialog = dialog_with_widgets()
    dialog._notebook.select.return_value = visible_tab
    dialog._apply_data(SelectionSummary(["Control"], {"Control": 3}, "A1:A4", False, None))
    assert dialog._notebook.select.call_args_list == [call(), call(visible_tab)]
    dialog._notebook.update_idletasks.assert_called_once_with()
    for tab in dialog._data_tabs:
        dialog._notebook.tab.assert_any_call(tab, state="normal")


def is_alive(root) -> bool:
    try:
        return bool(root.winfo_exists())
    except tk.TclError:
        return False


def discard_failed_root(ui_dialog) -> None:
    """Destroy the root a failed window build left behind.

    ttkbootstrap binds its Style singleton to the new root before it builds the
    theme. A TclError after that leaves the root alive and bound, and from 2.2
    on every later Window then raises RuntimeError (one root per process).
    """
    style = ui_dialog.ttkb.Style.get_instance() if ui_dialog.HAS_TTKB else None
    for root in (getattr(style, "master", None), getattr(tk, "_default_root", None)):
        if root is not None and is_alive(root):
            # On macOS, destroying a root that was never withdrawn crashes the next one.
            with suppress(tk.TclError):
                root.withdraw()
            with suppress(tk.TclError):
                root.destroy()
    if ui_dialog.HAS_TTKB:
        ui_dialog.ttkb.Style.instance = None
    gc.collect()


def open_root_or_skip(ui_dialog, attempts=2):
    """Open a real root window, retrying once; skip the test if Tk cannot."""
    errors = []
    for _ in range(attempts):
        try:
            return ui_dialog.ttkb.Window(themename="cosmo") if ui_dialog.HAS_TTKB else tk.Tk()
        except tk.TclError as exc:
            errors.append(str(exc))
        discard_failed_root(ui_dialog)
    pytest.skip("real Tk display unavailable: " + " | retry: ".join(errors))


@pytest.fixture
def selection_dialog(request):
    from xstars import ui_dialog

    root = open_root_or_skip(ui_dialog)
    root.withdraw()
    summary = SelectionSummary(["Control", "Drug"], {"Control": 3, "Drug": 3},
                               "Data!A1:B4", False, object())
    dialog = SettingsDialog([], {}, base_config=PrismConfig(),
                            hide_file_export=getattr(request, "param", False),
                            request_selection=lambda: summary)
    dialog._root = root
    dialog._build_ui()
    yield dialog
    with suppress(tk.TclError):
        root.destroy()
    del dialog
    # Finalize Tk callback cycles on the main thread before broker tests run.
    gc.collect()


@pytest.fixture
def failing_windows(monkeypatch):
    """Arm the next n ttkbootstrap windows to build fully, then raise TclError."""
    from xstars import ui_dialog

    if not ui_dialog.HAS_TTKB:
        pytest.skip("ttkbootstrap is not installed")
    real_window = ui_dialog.ttkb.Window
    failed = []

    def arm(failures):
        def window(*args, **kwargs):
            if len(failed) == failures:
                return real_window(*args, **kwargs)
            failed.append(real_window(*args, **kwargs))
            raise tk.TclError("simulated failure after the root was built")

        monkeypatch.setattr(ui_dialog.ttkb, "Window", window)
        return ui_dialog, failed

    yield arm
    # Finalize the failed roots on the main thread, as selection_dialog does.
    failed.clear()
    gc.collect()


def test_window_that_fails_once_is_destroyed_and_retried(failing_windows):
    ui_dialog, failed = failing_windows(1)
    root = open_root_or_skip(ui_dialog)
    try:
        assert [is_alive(window) for window in failed] == [False]
        assert is_alive(root)
        assert ui_dialog.ttkb.Style.get_instance().master is root
    finally:
        root.destroy()


def test_window_that_keeps_failing_skips_without_blocking_the_next_window(
        failing_windows, monkeypatch):
    ui_dialog, failed = failing_windows(2)
    with pytest.raises(pytest.skip.Exception) as skipped:
        open_root_or_skip(ui_dialog)
    if not failed:
        pytest.skip(str(skipped.value))  # this machine cannot open a Tk window at all
    assert "simulated failure" in str(skipped.value)
    assert not any(is_alive(window) for window in failed)
    monkeypatch.undo()
    root = open_root_or_skip(ui_dialog)
    try:
        assert is_alive(root)
        assert ui_dialog.ttkb.Style.get_instance().master is root
    finally:
        root.destroy()


@pytest.mark.parametrize("preset,expected_state", [("qpcr", "readonly"), ("wb", "disabled")])
def test_select_data_restores_error_space_child_only_for_qpcr(selection_dialog, preset, expected_state):
    dialog = selection_dialog
    dialog._exp_var.set(dialog._exp_label_map[preset])
    dialog._on_preset_change()
    assert str(dialog._error_space_combo.cget("state")) == "disabled"
    figure_tab = dialog._data_tabs[1]
    dialog._notebook.tab(figure_tab, state="normal")
    dialog._notebook.select(figure_tab)
    dialog._set_data_enabled()
    assert all(dialog._notebook.tab(tab, "state") == "disabled" for tab in dialog._data_tabs)
    assert dialog._notebook.select() == ""
    with patch.object(dialog._notebook, "select", wraps=dialog._notebook.select) as select, \
         patch.object(dialog._notebook, "update_idletasks",
                      wraps=dialog._notebook.update_idletasks) as redraw:
        dialog._on_select_data()
    select.assert_any_call(str(figure_tab))
    assert redraw.call_count == 2  # apply_data and selection callback finalization
    assert dialog._notebook.select() == str(figure_tab)
    assert str(dialog._error_space_combo.cget("state")) == expected_state
    assert all(dialog._notebook.tab(tab, "state") == "normal" for tab in dialog._data_tabs)
    if preset == "qpcr":
        assert not dialog._error_space_combo.instate(["disabled"])
    # Preset changes after unlocking must still apply their own restrictions.
    dialog._exp_var.set(dialog._exp_label_map["wb" if preset == "qpcr" else "qpcr"])
    dialog._on_preset_change()
    assert str(dialog._error_space_combo.cget("state")) == (
        "disabled" if preset == "qpcr" else "readonly"
    )


@pytest.mark.parametrize("selection_dialog", [True], indirect=True)
def test_select_data_preserves_wps_file_export_restrictions(selection_dialog):
    dialog = selection_dialog
    assert dialog.hide_file_export
    assert dialog._export_check.instate(["disabled"])
    dialog._on_select_data()
    for control in (dialog._export_check, dialog._export_fmt_combo,
                    dialog._export_dpi_combo, dialog._export_entry, dialog._browse_btn):
        assert control.instate(["disabled"])
    assert dialog._notebook.tab(dialog._data_tabs[3], "state") == "normal"
    assert dialog._notebook.select() == str(dialog._data_tabs[0])


def test_old_canvas_and_theme_settings_are_kept_but_not_shown(selection_dialog):
    dialog = selection_dialog
    assert not hasattr(dialog, "_canvas_var")
    dialog.config.canvas_mode = CanvasMode.PANEL
    dialog.config.bar_width = BarWidth.WIDE
    dialog.config.y_axis_scale = YAxisScale.FIT_DATA
    dialog.config.base_theme = BaseTheme.DARK
    dialog.config.journal_preset = JournalPreset.NATURE
    dialog.config.fig_width, dialog.config.fig_height = 6.0, 5.0
    dialog._on_select_data()
    with patch.object(PrismConfig, "save") as save:
        dialog._on_ok()
    save.assert_called_once()
    result = dialog.result
    assert (result.canvas_mode, result.bar_width, result.y_axis_scale) == (
        CanvasMode.PANEL, BarWidth.WIDE, YAxisScale.FIT_DATA)
    assert (result.base_theme, result.journal_preset) == (BaseTheme.DARK, JournalPreset.NATURE)
    assert (result.fig_width, result.fig_height) == (6.0, 5.0)


def test_style_size_and_palette_are_collected_and_reset(selection_dialog, tmp_path):
    dialog = selection_dialog
    theme = dialog._theme
    assert (theme.style.get(), theme.frame.get(), theme.size.get(), theme.palette.get()) == (
        "tint", False, "standard", "xstars")
    dialog._on_select_data()
    theme.style.set("open")
    theme.frame.set(True)
    with patch("xstars.config.DEFAULT_SETTINGS_PATH", tmp_path / "settings.json"):
        dialog._on_reset()
    assert (theme.style.get(), theme.frame.get(), theme.size.get(), theme.palette.get()) == (
        "tint", False, "standard", "xstars")
    theme.style.set("solid")
    theme.frame.set(True)
    theme.size.set("slides")
    theme.palette.set("lancet")
    with patch.object(PrismConfig, "save"):
        dialog._on_ok()
    result = dialog.result
    assert result.figure_style is FigureStyle.SOLID
    assert result.frame is True
    assert result.figure_size is FigureSize.SLIDES
    assert result.journal_palette is JournalPalette.LANCET
    assert result.palette == get_palette(PalettePreset.DEFAULT, JournalPalette.LANCET)
    assert result.palette_preset is PalettePreset.DEFAULT


def test_settings_window_offers_only_the_1_6_choices(selection_dialog):
    def texts(widget):
        for child in widget.winfo_children():
            try:
                yield str(child.cget("text"))
            except Exception:
                pass
            yield from texts(child)

    shown = set(texts(selection_dialog._root))
    assert {"Tint", "Open", "Solid", "Frame", "Paper", "Standard", "Slides",
            "XSTARS", "Colorblind", "Gray", "NPG", "Lancet", "NEJM"} <= shown
    for gone in ("Dark", "Minimal", "Base Theme", "Journal Typography", "Color Style",
                 "Pastel", "Deep", "Vibrant", "Muted", "Fixed size", "Canvas Size"):
        assert gone not in shown


def test_elisa_dialog_offers_the_theme_and_keeps_the_canvas(selection_dialog):
    import numpy as np

    from xstars.presets.elisa_dialog import ELISADialog
    from xstars.tools.standard_curve import fit_standard_curve

    config = PrismConfig(canvas_mode=CanvasMode.PANEL, bar_width=BarWidth.NARROW, fig_width=6,
                         figure_style=FigureStyle.OPEN)
    dialog: Any = ELISADialog(np.array([1, 10, 100]), np.array([.1, 1, 10]), config)
    dialog._root = selection_dialog._root
    with patch.object(dialog, "_on_fit"):
        dialog._build_ui()
    assert dialog._theme.style.get() == "open"
    dialog._fit_result = fit_standard_curve(dialog.conc, dialog.od, "linear")
    dialog._theme.size.set("paper")
    with patch.object(PrismConfig, "save"):
        dialog._on_ok()
    result = dialog.result.config
    assert result.canvas_mode is CanvasMode.PANEL
    assert result.bar_width is BarWidth.NARROW
    assert result.fig_width == 6
    assert result.figure_style is FigureStyle.OPEN
    assert result.figure_size is FigureSize.PAPER


def three_groups(dialog):
    dialog._apply_data(SelectionSummary(
        ["Control", "Drug A", "Drug B"], {"Control": 3, "Drug A": 3, "Drug B": 3},
        "Data!A1:C4", False, object(),
    ))


def test_bracket_picker_hides_selected_comparisons(selection_dialog, tmp_path):
    dialog = selection_dialog
    three_groups(dialog)
    assert dialog._bracket_summary.get() == "All brackets shown"

    def hide_first_two():
        window, choices = dialog._open_bracket_picker()
        assert list(choices) == dialog._comparison_pairs()
        first, second = list(choices)[:2]
        choices[first].set(False)
        choices[second].set(False)
        dialog._apply_bracket_picker(choices)
        window.destroy()
        return first, second, len(choices)

    hide_first_two()
    with patch("xstars.config.DEFAULT_SETTINGS_PATH", tmp_path / "settings.json"):
        dialog._on_reset()
    assert dialog._bracket_summary.get() == "All brackets shown"
    three_groups(dialog)
    first, second, total = hide_first_two()
    assert dialog._bracket_summary.get() == f"2 of {total} hidden"
    with patch.object(PrismConfig, "save"):
        dialog._on_ok()
    assert dialog.result.hidden_comparisons == [list(first), list(second)]


def test_bracket_picker_follows_control_mode(selection_dialog):
    dialog = selection_dialog
    three_groups(dialog)
    control = dialog.group_names[1]
    dialog._control_combo.set(control)
    pairs = dialog._comparison_pairs()
    assert pairs == [(control, name) for name in dialog.group_names if name != control]
    window, choices = dialog._open_bracket_picker()
    window.destroy()
    assert list(choices) == pairs


DOSE_HEADERS = ["Blank", "Control", "0.1uM", "1uM", "10uM", "100uM"]


def select_groups(dialog, groups, wells=3):
    sizes = dict.fromkeys(groups, wells)
    dialog._apply_data(SelectionSummary(groups, sizes, "A1", False, object()))
    dialog._exp_var.set(dialog._exp_label_map["cck8"])


def submit(dialog):
    with patch.object(PrismConfig, "save"):
        dialog._on_ok()
    return dialog.result


def test_viability_defaults_to_groups_without_ic50(selection_dialog):
    select_groups(selection_dialog, DOSE_HEADERS)
    assert "0.1, 1, 10, 100 µM" in selection_dialog._cck8_dose_label.cget("text")
    result = submit(selection_dialog)
    assert result.preset_readout is ViabilityReadout.VIABILITY
    assert result.preset_dose_figure is DoseFigure.GROUPS
    assert result.preset_fit_ic50 is False


@pytest.mark.parametrize("figure", list(DoseFigure))
@pytest.mark.parametrize("ic50", [True, False])
def test_figure_and_ic50_are_independent_choices(selection_dialog, figure, ic50):
    dialog = selection_dialog
    select_groups(dialog, DOSE_HEADERS)
    dialog._cck8_readout_var.set("Inhibition (%)")
    curve = figure is not DoseFigure.GROUPS
    dialog._cck8_groups_var.set(figure is not DoseFigure.DOSE_RESPONSE)
    dialog._cck8_curve_var.set(curve)
    dialog._cck8_ic50_var.set(ic50)
    dialog._sync_cck8()
    only_curve = figure is DoseFigure.DOSE_RESPONSE
    assert all(r.instate(["disabled"]) is only_curve for r in dialog._chart_radios)
    assert bool(dialog._cck8_axis_frame.winfo_manager()) is curve
    assert bool(dialog._cck8_fit_frame.winfo_manager()) is (curve or ic50)
    result = submit(dialog)
    assert result.preset_readout is ViabilityReadout.INHIBITION
    assert result.preset_dose_figure is figure
    assert result.preset_fit_ic50 is ic50


def test_at_least_one_figure_stays_selected(selection_dialog):
    dialog = selection_dialog
    select_groups(dialog, DOSE_HEADERS)
    dialog._cck8_groups_var.set(False)
    dialog._sync_cck8()
    assert submit(dialog).preset_dose_figure is DoseFigure.GROUPS


def test_headers_without_concentrations_lock_curve_and_ic50_with_a_reason(selection_dialog):
    dialog = selection_dialog
    select_groups(dialog, DOSE_HEADERS)
    dialog._cck8_curve_var.set(True)
    dialog._cck8_groups_var.set(False)
    dialog._cck8_ic50_var.set(True)
    select_groups(dialog, ["Control", "siRNA-1", "siRNA-2"])
    assert dialog._cck8_curve_check.instate(["disabled"])
    assert dialog._cck8_ic50_check.instate(["disabled"])
    assert "'siRNA-1' is not a concentration" in dialog._cck8_dose_label.cget("text")
    assert not any(r.instate(["disabled"]) for r in dialog._chart_radios)
    result = submit(dialog)
    assert result.preset_dose_figure is DoseFigure.GROUPS
    assert result.preset_fit_ic50 is False


def test_reselecting_dose_data_keeps_curve_and_ic50(selection_dialog):
    """Control and blank change one by one; the choices must survive that."""
    dialog = selection_dialog
    select_groups(dialog, ["BG-1", "Control", "1 nM", "10 nM", "100 nM"])
    dialog._cck8_blank_var.set("BG-1")
    dialog._sync_cck8()
    dialog._cck8_curve_var.set(True)
    dialog._cck8_groups_var.set(False)
    dialog._cck8_ic50_var.set(True)
    select_groups(dialog, DOSE_HEADERS)
    assert dialog._cck8_blank_var.get() == "Blank"
    result = submit(dialog)
    assert result.preset_dose_figure is DoseFigure.DOSE_RESPONSE
    assert result.preset_fit_ic50 is True


def test_choosing_the_blank_group_rereads_the_headers(selection_dialog):
    dialog = selection_dialog
    select_groups(dialog, ["BG-1", "Control", "1 nM", "10 nM", "100 nM"])
    assert "'BG-1' is not a concentration" in dialog._cck8_dose_label.cget("text")
    dialog._cck8_blank_combo.set("BG-1")
    dialog._cck8_blank_combo.event_generate("<<ComboboxSelected>>")
    assert "1, 10, 100 nM" in dialog._cck8_dose_label.cget("text")


def test_other_presets_keep_all_chart_types(selection_dialog):
    dialog = selection_dialog
    select_groups(dialog, DOSE_HEADERS)
    dialog._cck8_groups_var.set(False)
    dialog._cck8_curve_var.set(True)
    dialog._sync_cck8()
    assert all(r.instate(["disabled"]) for r in dialog._chart_radios)
    dialog._exp_var.set(dialog._exp_label_map["wb"])
    assert not any(r.instate(["disabled"]) for r in dialog._chart_radios)


def test_transform_only_dialog_collects_readout(selection_dialog):
    dialog: Any = TransformOnlyDialog(
        DOSE_HEADERS, {}, PrismConfig(experiment_preset=ExperimentPreset.CCK8)
    )
    dialog._root = tk.Toplevel(selection_dialog._root)
    dialog._build_ui()
    dialog._cck8_readout_var.set("Inhibition (%)")
    dialog._on_ok()
    assert dialog.result.preset_readout is ViabilityReadout.INHIBITION


def test_box_plot_is_offered_only_with_enough_wells(selection_dialog):
    dialog = selection_dialog
    select_groups(dialog, DOSE_HEADERS, wells=5)
    dialog._cck8_curve_var.set(True)
    dialog._cck8_box_var.set(True)
    dialog._sync_cck8()
    assert not dialog._cck8_box_check.instate(["disabled"])
    select_groups(dialog, DOSE_HEADERS, wells=4)
    assert dialog._cck8_box_check.instate(["disabled"])
    assert submit(dialog).preset_dose_box is False


@pytest.mark.parametrize("curve", [True, False])
def test_box_plot_is_collected_only_with_the_curve(selection_dialog, curve):
    dialog = selection_dialog
    select_groups(dialog, DOSE_HEADERS, wells=6)
    dialog._cck8_curve_var.set(curve)
    dialog._cck8_box_var.set(True)
    dialog._sync_cck8()
    assert submit(dialog).preset_dose_box is curve


@pytest.mark.parametrize("preset", ["none", "wb", "qpcr", "cck8", "elisa",
                                    "ldh", "luciferase", "migration", "superplot"])
def test_settings_window_has_no_explanatory_text(selection_dialog, preset):
    """Explanations belong in the release notes and README, not in the window."""
    dialog = selection_dialog
    select_groups(dialog, DOSE_HEADERS, wells=6)
    dialog._exp_var.set(dialog._exp_label_map[preset])
    dialog._cck8_curve_var.set(True)
    dialog._cck8_ic50_var.set(True)
    dialog._sync_cck8()
    # Reports on the data, not explanations: the selection, the doses, and
    # the one line on detected scores
    reports = (dialog._summary_label, dialog._cck8_dose_label, dialog._ordinal_hint)

    def labels(widget):
        for child in widget.winfo_children():
            if child.winfo_class() == "TLabel" and child not in reports:
                yield str(child.cget("text"))
            yield from labels(child)

    long = [text for text in labels(dialog._root) if len(text) > 25]
    assert long == []


# ── Statistics box: test, post-hoc, comparisons, Paired ─────────────────

def posthoc_offer(dialog):
    return list(dialog._posthoc_combo.cget("values")), dialog._posthoc_var.get()


def pick(combo, variable, label, picked):
    variable.set(label)
    picked()


def test_two_groups_default_to_auto_without_posthoc(selection_dialog):
    dialog = selection_dialog
    dialog._apply_data(SelectionSummary(
        ["Control", "Drug"], {"Control": 3, "Drug": 3}, "A1", False, object()))
    assert dialog._method_var.get() == "Auto (Unpaired t-test)"
    assert list(dialog._method_combo.cget("values")) == [
        "Auto (Unpaired t-test)", "Unpaired t-test", "Welch's t-test", "Mann-Whitney"]
    assert posthoc_offer(dialog) == ([], "")
    assert str(dialog._posthoc_combo.cget("state")) == "disabled"
    result = submit(dialog)
    assert result.stats_method is StatsMethod.AUTO
    assert result.posthoc is PostHoc.AUTO
    assert result.comparisons is ComparisonMode.VS_CONTROL
    assert result.control_group == "Control"


def test_posthoc_follows_the_comparisons(selection_dialog):
    dialog = selection_dialog
    three_groups(dialog)
    assert dialog._control_combo.get() == "Control"
    assert posthoc_offer(dialog) == (["Dunnett", "Holm-Šídák", "Bonferroni"], "Dunnett")
    dialog._control_combo.set("All pairwise")
    dialog._on_comparison_picked()
    assert posthoc_offer(dialog) == (["Tukey", "Holm-Šídák", "Bonferroni"], "Tukey")
    result = submit(dialog)
    assert result.comparisons is ComparisonMode.ALL_PAIRS
    assert result.posthoc is PostHoc.AUTO  # the recommended test is sent as Auto


def test_user_choice_of_method_and_posthoc(selection_dialog):
    dialog = selection_dialog
    three_groups(dialog)
    dialog._control_combo.set("All pairwise")
    dialog._on_comparison_picked()
    dialog._method_var.set("One-way ANOVA")
    dialog._sync_posthoc()
    assert posthoc_offer(dialog) == (["Tukey", "Holm-Šídák", "Bonferroni"], "Tukey")
    pick(dialog._posthoc_combo, dialog._posthoc_var, "Bonferroni", dialog._on_posthoc_picked)
    result = submit(dialog)
    assert result.stats_method is StatsMethod.EQUAL_VARIANCE
    assert result.posthoc is PostHoc.BONFERRONI


def test_a_picked_posthoc_that_no_longer_fits_falls_back(selection_dialog):
    dialog = selection_dialog
    three_groups(dialog)
    dialog._control_combo.set("All pairwise")
    dialog._on_comparison_picked()
    pick(dialog._posthoc_combo, dialog._posthoc_var, "Holm-Šídák", dialog._on_posthoc_picked)
    dialog._method_var.set("Kruskal-Wallis")
    dialog._sync_posthoc()
    assert posthoc_offer(dialog) == (["Dunn"], "Dunn")
    dialog._method_var.set("Auto (One-way ANOVA)")
    dialog._sync_posthoc()
    assert dialog._posthoc_var.get() == "Tukey"


def test_paired_offers_paired_methods(selection_dialog):
    dialog = selection_dialog
    three_groups(dialog)
    dialog._method_var.set("One-way ANOVA")
    dialog._paired_var.set(True)
    dialog._sync_test_choices()
    assert list(dialog._method_combo.cget("values")) == [
        "Auto (Repeated-measures ANOVA)", "Repeated-measures ANOVA", "Friedman"]
    assert dialog._method_var.get() == "Repeated-measures ANOVA"
    assert posthoc_offer(dialog) == (["Holm", "Bonferroni"], "Holm")
    dialog._paired_var.set(False)
    dialog._sync_test_choices()
    assert dialog._method_var.get() == "Welch's ANOVA"
    dialog._paired_var.set(True)
    dialog._sync_test_choices()
    result = submit(dialog)
    assert result.paired is True
    assert result.stats_method is StatsMethod.WELCH


def test_reset_returns_the_test_to_auto(selection_dialog, tmp_path):
    dialog = selection_dialog
    three_groups(dialog)
    dialog._method_var.set("Kruskal-Wallis")
    dialog._data_type_var.set("Ordinal (scores)")
    dialog._paired_var.set(True)
    dialog._sync_test_choices()
    with patch("xstars.config.DEFAULT_SETTINGS_PATH", tmp_path / "settings.json"):
        dialog._on_reset()
    assert dialog._method_var.get() == "Auto (One-way ANOVA)"
    assert dialog._data_type_var.get() == "Auto-detect"
    assert dialog._paired_var.get() is False
    assert dialog._posthoc_var.get() == "Dunnett"


def scored_groups(dialog):
    dialog._apply_data(SelectionSummary(
        ["Sham", "MCAO", "Drug"], {"Sham": 8, "MCAO": 8, "Drug": 8},
        "Data!A1:C9", False, object(), looks_ordinal=True,
    ))


def test_scores_make_auto_run_the_rank_tests(selection_dialog):
    dialog = selection_dialog
    scored_groups(dialog)
    assert dialog._data_type_var.get() == "Auto-detect"
    assert dialog._method_var.get() == "Auto (Kruskal-Wallis)"
    assert posthoc_offer(dialog) == (["Dunn"], "Dunn")
    result = submit(dialog)
    assert result.stats_method is StatsMethod.AUTO
    assert result.data_type is DataType.AUTO
    assert result.posthoc is PostHoc.AUTO


def test_one_line_says_why_auto_runs_rank_tests(selection_dialog):
    dialog = selection_dialog
    scored_groups(dialog)
    assert dialog._ordinal_hint.winfo_manager() == "grid"
    assert dialog._ordinal_hint.cget("text") == (
        "Ordinal data detected, using rank tests. Set Data type to Continuous for ANOVA."
    )
    dialog._data_type_var.set("Continuous")
    dialog._sync_test_choices()
    assert dialog._ordinal_hint.winfo_manager() == ""
    dialog._data_type_var.set("Auto-detect")
    dialog._sync_test_choices()
    dialog._method_var.set("One-way ANOVA")  # a chosen test needs no reason
    dialog._sync_posthoc()
    assert dialog._ordinal_hint.winfo_manager() == ""
    dialog._apply_data(SelectionSummary(
        ["Sham", "MCAO"], {"Sham": 8, "MCAO": 8}, "A1", False, object(), looks_ordinal=True))
    dialog._method_var.set("Auto (Mann-Whitney)")
    dialog._sync_posthoc()
    assert str(dialog._ordinal_hint.cget("text")).endswith("for a t-test.")
    three_groups(dialog)  # measurements
    assert dialog._ordinal_hint.winfo_manager() == ""


def test_data_type_overrides_what_auto_runs(selection_dialog):
    dialog = selection_dialog
    scored_groups(dialog)
    dialog._data_type_var.set("Continuous")
    dialog._sync_test_choices()
    assert dialog._method_var.get() == "Auto (One-way ANOVA)"
    assert posthoc_offer(dialog)[1] == "Dunnett"  # Sham is the control
    with patch.object(dialog._root, "destroy"):  # OK closes the window
        assert submit(dialog).data_type is DataType.CONTINUOUS
    three_groups(dialog)
    dialog._data_type_var.set("Ordinal (scores)")
    dialog._sync_test_choices()
    assert dialog._method_var.get() == "Auto (Kruskal-Wallis)"
    assert submit(dialog).data_type is DataType.ORDINAL


def test_a_chosen_test_keeps_its_place_when_the_names_change(selection_dialog):
    dialog = selection_dialog
    three_groups(dialog)
    dialog._method_var.set("Welch's ANOVA")
    dialog._sync_test_choices()
    dialog._apply_data(SelectionSummary(
        ["Control", "Drug"], {"Control": 3, "Drug": 3}, "A1", False, object()))
    assert dialog._method_var.get() == "Welch's t-test"
    assert submit(dialog).stats_method is StatsMethod.WELCH


@pytest.mark.parametrize("method", [0, 1, 2, 3])  # position in the Test list
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("compare", ["All pairwise", "Control"])
@pytest.mark.parametrize("data_type", ["Auto-detect", "Continuous", "Ordinal (scores)"])
def test_every_offered_choice_runs(selection_dialog, method, paired, compare, data_type):
    """Whatever the dialog offers, the engine accepts."""
    import pandas as pd

    from xstars.stats_engine import StatsEngine

    dialog = selection_dialog
    three_groups(dialog)
    dialog._control_combo.set(compare)
    dialog._on_comparison_picked()
    dialog._paired_var.set(paired)
    dialog._data_type_var.set(data_type)
    dialog._sync_test_choices()
    offered = list(dialog._method_combo.cget("values"))
    if method >= len(offered):
        return  # paired data have one parametric choice
    dialog._method_var.set(offered[method])
    dialog._sync_test_choices()
    data = pd.DataFrame({"Control": [1.0, 1.4, 0.9, 1.2], "Drug A": [1.9, 2.3, 1.6, 2.2],
                         "Drug B": [1.1, 1.8, 1.3, 1.0]})
    labels = list(dialog._posthoc_combo.cget("values")) or [""]
    with patch.object(dialog._root, "destroy"):  # OK closes the window
        for label in labels:
            if label:
                dialog._posthoc_var.set(label)
                dialog._on_posthoc_picked()
            result = StatsEngine(submit(dialog)).analyze(data)
            assert result.method.endswith(label)


def test_labeled_rows_choose_the_reference_and_record_the_run(selection_dialog):
    from xstars.last_run import load_last_run

    dialog = selection_dialog
    dialog._apply_data(SelectionSummary(
        ["Control", "Drug"], {"Control": 2, "Drug": 2}, "A1", True, object(),
        row_labels=["GAPDH", "p-AKT", "Vinculin", "GAPDH"],
    ))
    dialog._exp_var.set(dialog._exp_label_map["wb"])
    dialog._on_preset_change()
    assert dialog._wb_reference_row.winfo_manager() == "pack"
    assert list(dialog._wb_reference_combo.cget("values")) == ["GAPDH", "p-AKT", "Vinculin"]
    assert dialog._wb_reference_var.get() == "Vinculin"  # last recognised name
    dialog._wb_reference_var.set("GAPDH")
    result = submit(dialog)
    assert result.preset_has_reference is True
    assert result.preset_reference_protein == "GAPDH"
    last = load_last_run()
    assert last is not None and last.labeled is True
    assert last.groups == ["Control", "Drug"]
    assert last.config.preset_reference_protein == "GAPDH"


def test_unlabeled_rows_hide_the_reference_choice(selection_dialog):
    from xstars.last_run import load_last_run

    dialog = selection_dialog
    select_groups(dialog, ["Control", "Drug"], wells=4)
    dialog._exp_var.set(dialog._exp_label_map["qpcr"])
    dialog._on_preset_change()
    dialog._qpcr_ref_var.set(True)
    dialog._on_qpcr_ref_toggle()
    assert dialog._qpcr_reference_row.winfo_manager() == ""
    result = submit(dialog)
    assert result.preset_reference_gene == ""
    assert load_last_run().labeled is False


def test_letters_lock_the_comparisons_to_all_pairs(selection_dialog):
    dialog = selection_dialog
    dialog._on_select_data()
    assert dialog._control_combo.get() == "Control"  # a recognised control
    dialog._annot_var.set(AnnotationFormat.LETTERS.value)
    dialog._sync_annotation()
    assert dialog._control_combo.get() == "All pairwise"
    assert str(dialog._control_combo.cget("state")) == "disabled"
    assert str(dialog._ns_check.cget("state")) == "disabled"
    assert str(dialog._bracket_button.cget("state")) == "disabled"
    assert dialog._bracket_summary.get() == "Letters replace brackets"
    with patch("xstars.ui_dialog.PrismConfig.save"):
        dialog._on_ok()
    assert dialog.result.annotation_format is AnnotationFormat.LETTERS
    assert dialog.result.comparisons is ComparisonMode.ALL_PAIRS
    assert dialog.result.control_group is None


def test_leaving_letters_brings_the_control_comparison_back(selection_dialog):
    dialog = selection_dialog
    dialog._on_select_data()
    dialog._annot_var.set(AnnotationFormat.LETTERS.value)
    dialog._sync_annotation()
    dialog._annot_var.set(AnnotationFormat.STARS.value)
    dialog._sync_annotation()
    assert dialog._control_combo.get() == "Control"
    assert str(dialog._control_combo.cget("state")) == "readonly"
    assert str(dialog._ns_check.cget("state")) == "normal"
    assert dialog._bracket_summary.get() == "All brackets shown"


# ── Grouped chart (1.8) ─────────────────────────────────────────────────


def select_labeled(dialog, groups=("Control", "Low", "High"), labels=("0 h", "6 h", "24 h")):
    summary = SelectionSummary(
        list(groups), {g: 4 for g in groups}, "Data!A1:D13", True, object(),
        row_labels=[label for label in labels for _ in range(4)],
    )
    dialog.request_selection = lambda: summary
    dialog._on_select_data()


def test_grouped_chart_needs_a_label_column(selection_dialog):
    dialog = selection_dialog
    dialog._on_select_data()  # Control, Drug: no labels
    assert dialog._grouped_check.instate(["disabled"])
    assert dialog._swap_check.instate(["disabled"])
    with patch("xstars.ui_dialog.PrismConfig.save"), patch("xstars.ui_dialog.save_last_run"):
        dialog._on_ok()
    assert dialog.result.grouped_chart is False


def test_numbers_in_the_first_column_become_clusters_when_grouped(selection_dialog):
    dialog = selection_dialog
    payload = object()
    clusters = SelectionSummary(
        ["Control", "Drug"], {"Control": 4, "Drug": 4}, "Data!A1:C13", False, payload,
        row_labels=[day for day in ("1", "3", "7") for _ in range(4)],
    )
    summary = SelectionSummary(
        ["Day", "Control", "Drug"], {"Day": 12, "Control": 12, "Drug": 12},
        "Data!A1:C13", False, payload, numeric_clusters=clusters,
    )
    dialog.request_selection = lambda: summary
    dialog._on_select_data()
    # Numbers are data until the user asks for the grouped chart.
    assert not dialog._grouped_check.instate(["disabled"])
    assert not dialog._grouped_var.get()
    assert dialog.group_names == ["Day", "Control", "Drug"]
    assert dialog._exp_var.get() == dialog._exp_label_map["none"]

    dialog._grouped_var.set(True)
    dialog._on_grouped_toggle()
    assert dialog._grouped() and dialog._grouped_mode() is GroupedStats.TWO_WAY
    assert dialog.group_names == ["Control", "Drug"]
    assert list(dialog._control_combo.cget("values")) == ["All pairwise", "Control", "Drug"]
    assert "Day" not in dialog._summary_label.cget("text")
    dialog._swap_var.set(True)
    dialog._sync_grouped()
    assert list(dialog._control_combo.cget("values")) == ["All pairwise", "1", "3", "7"]
    dialog._swap_var.set(False)
    dialog._sync_grouped()
    with patch("xstars.ui_dialog.PrismConfig.save"), \
            patch("xstars.ui_dialog.save_last_run") as save:
        dialog._on_ok()
    assert dialog.result.grouped_chart and dialog.selected_payload is payload
    assert save.call_args.args[1:] == (["Control", "Drug"], True)


def test_unticking_the_grouped_chart_gives_the_number_column_back(selection_dialog):
    dialog = selection_dialog
    clusters = SelectionSummary(
        ["Control", "Drug"], {"Control": 4, "Drug": 4}, "Data!A1:C13", False, object(),
        row_labels=[day for day in ("1", "3", "7") for _ in range(4)],
    )
    summary = SelectionSummary(
        ["Day", "Control", "Drug"], {"Day": 12, "Control": 12, "Drug": 12},
        "Data!A1:C13", False, object(), numeric_clusters=clusters,
    )
    dialog.request_selection = lambda: summary
    dialog._on_select_data()
    dialog._grouped_var.set(True)
    dialog._on_grouped_toggle()
    dialog._grouped_var.set(False)
    dialog._on_grouped_toggle()
    assert dialog.group_names == ["Day", "Control", "Drug"] and dialog.row_labels == []
    assert list(dialog._control_combo.cget("values")) == [
        "All pairwise", "Day", "Control", "Drug",
    ]
    assert not dialog._grouped_check.instate(["disabled"])
    # Reset unticks the chart, so it gives the column back as well.
    dialog._grouped_var.set(True)
    dialog._on_grouped_toggle()
    with patch("xstars.config.DEFAULT_SETTINGS_PATH") as path:
        path.exists.return_value = False
        dialog._on_reset()
    assert not dialog._grouped_var.get() and dialog.row_labels == []
    assert dialog.group_names == ["Day", "Control", "Drug"]
    assert "Day" in dialog._summary_label.cget("text")
    # A selection without such a column switches the chart off again.
    dialog._grouped_var.set(True)
    dialog._on_grouped_toggle()
    plain = SelectionSummary(["Control", "Drug"], {"Control": 3, "Drug": 3},
                             "Data!A1:B4", False, object())
    dialog.request_selection = lambda: plain
    dialog._on_select_data()
    assert not dialog._grouped_var.get() and dialog._grouped_check.instate(["disabled"])
    assert dialog.group_names == ["Control", "Drug"]


def test_grouped_chart_without_a_preset_runs_two_way_anova(selection_dialog):
    dialog = selection_dialog
    select_labeled(dialog)
    dialog._exp_var.set(dialog._exp_label_map["none"])
    dialog._on_preset_change()
    assert not dialog._grouped_check.instate(["disabled"])
    dialog._grouped_var.set(True)
    dialog._paired_var.set(True)
    dialog._sync_grouped()
    assert dialog._grouped_mode() is GroupedStats.TWO_WAY
    assert not dialog._cluster_letters_check.instate(["disabled"])
    assert dialog._paired_check.instate(["disabled"]) and not dialog._paired_var.get()
    assert list(dialog._posthoc_combo.cget("values")) == ["Dunnett", "Holm-Šídák", "Bonferroni"]
    assert list(dialog._method_combo.cget("values")) == ["Two-way ANOVA"]
    assert dialog._method_var.get() == "Two-way ANOVA"
    line = next(r for r in dialog._chart_radios if str(r.cget("value")) == "line")
    assert line.instate(["disabled"])
    dialog._cluster_letters_var.set(True)
    with patch("xstars.ui_dialog.PrismConfig.save"), patch("xstars.ui_dialog.save_last_run"):
        dialog._on_ok()
    result = dialog.result
    assert result.grouped_chart and result.cluster_letters and not result.swap_factors
    assert result.grouped_stats is GroupedStats.AUTO
    assert result.control_group == "Control" and not result.paired


def test_scores_in_a_two_way_chart_are_not_said_to_get_rank_tests(selection_dialog):
    dialog = selection_dialog
    groups = ["Sham", "Model", "Drug"]
    dialog._apply_data(SelectionSummary(
        groups, {g: 18 for g in groups}, "Data!A1:D19", True, object(),
        row_labels=[day for day in ("Day 1", "Day 3", "Day 7") for _ in range(6)],
        looks_ordinal=True,
    ))
    dialog._exp_var.set(dialog._exp_label_map["none"])
    dialog._on_preset_change()
    dialog._grouped_var.set(True)
    dialog._on_grouped_toggle()
    assert dialog._method_var.get() == "Two-way ANOVA"
    assert dialog._ordinal_hint.cget("text") == (
        "Ordinal data detected. Two-way ANOVA treats scores as measurements; "
        "choose Each cluster separately for rank tests."
    )
    dialog._grouped_stats_var.set("Each cluster separately")
    dialog._sync_grouped()
    assert str(dialog._ordinal_hint.cget("text")).startswith(
        "Ordinal data detected, using rank tests."
    )


def test_grouped_chart_with_wb_analyses_each_target(selection_dialog):
    dialog = selection_dialog
    select_labeled(dialog, labels=("p-AKT", "p-ERK", "GAPDH"))
    assert dialog._exp_var.get() == dialog._exp_label_map["wb"]  # labels pick WB
    dialog._grouped_var.set(True)
    dialog._cluster_letters_var.set(True)
    dialog._sync_grouped()
    assert dialog._grouped_mode() is GroupedStats.PER_CLUSTER
    assert len(dialog._method_combo.cget("values")) > 1  # the one-way choices
    assert dialog._cluster_letters_check.instate(["disabled"])
    assert not dialog._paired_check.instate(["disabled"])
    with patch("xstars.ui_dialog.PrismConfig.save"), patch("xstars.ui_dialog.save_last_run"):
        dialog._on_ok()
    assert dialog.result.grouped_chart and not dialog.result.cluster_letters
    assert dialog.result.experiment_preset is ExperimentPreset.WB


def test_swapping_a_grouped_chart_compares_the_labels(selection_dialog):
    dialog = selection_dialog
    select_labeled(dialog)
    dialog._exp_var.set(dialog._exp_label_map["none"])
    dialog._on_preset_change()
    dialog._grouped_var.set(True)
    dialog._swap_var.set(True)
    dialog._sync_grouped()
    assert list(dialog._control_combo.cget("values")) == ["All pairwise", "0 h", "6 h", "24 h"]
    assert dialog._comparison_pairs()[0] == ("0 h", "6 h")
    dialog._swap_var.set(False)
    dialog._sync_grouped()
    assert dialog._control_combo.get() == "Control"


def test_reset_turns_the_grouped_chart_off(selection_dialog):
    dialog = selection_dialog
    select_labeled(dialog)
    dialog._grouped_var.set(True)
    dialog._swap_var.set(True)
    dialog._sync_grouped()
    with patch("xstars.config.DEFAULT_SETTINGS_PATH") as path:
        path.exists.return_value = False
        dialog._on_reset()
    assert not dialog._grouped_var.get() and not dialog._swap_var.get()
    assert dialog._swap_check.instate(["disabled"])


def test_wb_asks_what_the_replicates_are_instead_of_paired(selection_dialog):
    dialog = selection_dialog
    select_groups(dialog, ["Con", "siRNA"], wells=3)
    dialog._paired_var.set(True)
    dialog._exp_var.set(dialog._exp_label_map["wb"])
    dialog._on_preset_change()
    assert dialog._paired_check.winfo_manager() == ""  # one place decides
    independent, per_row = dialog._wb_design_radios
    assert not dialog._wb_matched_var.get()
    assert dialog._method_labels[StatsMethod.AUTO] == "Auto (Unpaired t-test)"
    assert dialog._wb_normalize_frame.winfo_manager() == ""

    per_row.invoke()
    assert dialog._wb_normalize_frame.winfo_manager() == "pack"
    assert dialog._method_labels[StatsMethod.AUTO] == "Auto (Ratio paired t-test)"
    assert dialog._wb_normalize_var.get() == WBNormalize.EACH_ROW.value

    # Another preset has Paired, as it was left; coming back keeps the WB choice
    dialog._exp_var.set(dialog._exp_label_map["qpcr"])
    dialog._on_preset_change()
    assert dialog._paired_check.winfo_manager() == "grid"
    assert dialog._method_labels[StatsMethod.AUTO] == "Auto (Paired t-test)"
    dialog._exp_var.set(dialog._exp_label_map["wb"])
    dialog._on_preset_change()
    assert dialog._method_labels[StatsMethod.AUTO] == "Auto (Ratio paired t-test)"

    dialog._wb_normalize_var.set(WBNormalize.CONTROL_MEAN.value)
    result = submit(dialog)
    assert result.preset_wb_matched and not result.paired
    assert result.preset_wb_normalize is WBNormalize.CONTROL_MEAN


def test_independent_wb_samples_are_never_paired(selection_dialog):
    dialog = selection_dialog
    select_groups(dialog, ["Con", "A", "B"], wells=3)
    dialog._paired_var.set(True)  # set before the preset was picked
    dialog._exp_var.set(dialog._exp_label_map["wb"])
    dialog._on_preset_change()
    independent, per_row = dialog._wb_design_radios
    per_row.invoke()
    assert dialog._posthoc_var.get() == "Holm"  # matched rows
    independent.invoke()
    assert dialog._wb_normalize_frame.winfo_manager() == ""
    assert dialog._method_labels[StatsMethod.AUTO] == "Auto (One-way ANOVA)"
    result = submit(dialog)
    assert not result.preset_wb_matched and not result.paired


def test_two_way_wb_chart_locks_one_experiment_per_row(selection_dialog):
    dialog = selection_dialog
    select_labeled(dialog, labels=("p-AKT", "p-ERK", "GAPDH"))
    per_row = dialog._wb_design_radios[1]
    per_row.invoke()
    dialog._grouped_var.set(True)
    dialog._sync_grouped()  # each protein on its own: allowed
    assert dialog._wb_matched() and not per_row.instate(["disabled"])
    dialog._grouped_stats_var.set("Two-way ANOVA")
    dialog._sync_grouped()
    assert not dialog._wb_matched() and per_row.instate(["disabled"])
    dialog._grouped_stats_var.set("Each cluster separately")
    dialog._sync_grouped()
    assert not per_row.instate(["disabled"])
