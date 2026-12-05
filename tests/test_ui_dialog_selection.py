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
    BarWidth,
    CanvasMode,
    ComparisonMode,
    DoseFigure,
    ExperimentPreset,
    PostHoc,
    PrismConfig,
    StatsMethod,
    ViabilityReadout,
    YAxisScale,
)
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


@pytest.mark.parametrize("mode", list(CanvasMode))
@pytest.mark.parametrize("bar_width", list(BarWidth))
def test_canvas_mode_collected_and_custom_size_preserved(selection_dialog, mode, bar_width):
    dialog = selection_dialog
    assert dialog._canvas_var.get() == "fixed"
    assert dialog._bar_width_var.get() == "medium"
    dialog._on_select_data()
    dialog._canvas_var.set(mode.value)
    dialog._bar_width_var.set(bar_width.value)
    dialog.config.fig_width = 6.0
    dialog.config.fig_height = 5.0
    with patch.object(PrismConfig, "save") as save:
        dialog._on_ok()
    save.assert_called_once()
    assert dialog.result.canvas_mode is mode
    assert dialog.result.bar_width is bar_width
    assert (dialog.result.fig_width, dialog.result.fig_height) == (6.0, 5.0)


def test_reset_restores_fixed_canvas(selection_dialog, tmp_path):
    dialog = selection_dialog
    dialog._canvas_var.set("panel")
    dialog._bar_width_var.set("wide")
    with patch("xstars.config.DEFAULT_SETTINGS_PATH", tmp_path / "settings.json"):
        dialog._on_reset()
    assert dialog._canvas_var.get() == "fixed"
    assert dialog._bar_width_var.get() == "medium"


def test_elisa_dialog_initializes_and_collects_canvas_mode(selection_dialog):
    import numpy as np

    from xstars.presets.elisa_dialog import ELISADialog
    from xstars.tools.standard_curve import fit_standard_curve

    config = PrismConfig(canvas_mode=CanvasMode.PANEL, bar_width=BarWidth.NARROW, fig_width=6)
    dialog: Any = ELISADialog(np.array([1, 10, 100]), np.array([.1, 1, 10]), config)
    dialog._root = selection_dialog._root
    with patch.object(dialog, "_on_fit"):
        dialog._build_ui()
    assert dialog._canvas_var.get() == "panel"
    assert dialog._bar_width_var.get() == "narrow"
    dialog._fit_result = fit_standard_curve(dialog.conc, dialog.od, "linear")
    dialog._canvas_var.set("fixed")
    dialog._bar_width_var.set("wide")
    with patch.object(PrismConfig, "save"):
        dialog._on_ok()
    assert dialog.result.config.canvas_mode is CanvasMode.FIXED
    assert dialog.result.config.bar_width is BarWidth.WIDE
    assert dialog.result.config.fig_width == 6


def test_y_axis_scale_collected_and_reset(selection_dialog, tmp_path):
    dialog = selection_dialog
    assert dialog._y_axis_var.get() == "fit_brackets"
    dialog._on_select_data()
    dialog._y_axis_var.set("fit_data")
    with patch("xstars.config.DEFAULT_SETTINGS_PATH", tmp_path / "settings.json"):
        dialog._on_reset()
    assert dialog._y_axis_var.get() == "fit_brackets"
    dialog._y_axis_var.set("fit_data")
    with patch.object(PrismConfig, "save"):
        dialog._on_ok()
    assert dialog.result.y_axis_scale is YAxisScale.FIT_DATA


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


@pytest.mark.parametrize("preset", ["none", "wb", "qpcr", "cck8", "elisa"])
def test_settings_window_has_no_explanatory_text(selection_dialog, preset):
    """Explanations belong in the release notes and README, not in the window."""
    dialog = selection_dialog
    select_groups(dialog, DOSE_HEADERS, wells=6)
    dialog._exp_var.set(dialog._exp_label_map[preset])
    dialog._cck8_curve_var.set(True)
    dialog._cck8_ic50_var.set(True)
    dialog._sync_cck8()
    reports = (dialog._summary_label, dialog._cck8_dose_label)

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
    assert dialog._method_var.get() == "Auto"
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
    assert posthoc_offer(dialog) == (["Dunnett T3"], "Dunnett T3")
    assert str(dialog._posthoc_combo.cget("state")) == "disabled"
    dialog._control_combo.set("All pairwise")
    dialog._on_comparison_picked()
    assert posthoc_offer(dialog) == (["Games-Howell", "Dunnett T3"], "Games-Howell")
    result = submit(dialog)
    assert result.comparisons is ComparisonMode.ALL_PAIRS
    assert result.posthoc is PostHoc.AUTO  # the recommended test is sent as Auto


def test_user_choice_of_method_and_posthoc(selection_dialog):
    dialog = selection_dialog
    three_groups(dialog)
    dialog._control_combo.set("All pairwise")
    dialog._on_comparison_picked()
    dialog._method_var.set("Parametric, equal SD")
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
    pick(dialog._posthoc_combo, dialog._posthoc_var, "Dunnett T3", dialog._on_posthoc_picked)
    dialog._method_var.set("Nonparametric")
    dialog._sync_posthoc()
    assert posthoc_offer(dialog) == (["Dunn"], "Dunn")
    dialog._method_var.set("Auto")
    dialog._sync_posthoc()
    assert dialog._posthoc_var.get() == "Games-Howell"


def test_paired_offers_paired_methods(selection_dialog):
    dialog = selection_dialog
    three_groups(dialog)
    dialog._method_var.set("Parametric, equal SD")
    dialog._paired_var.set(True)
    dialog._sync_test_choices()
    assert list(dialog._method_combo.cget("values")) == ["Auto", "Parametric", "Nonparametric"]
    assert dialog._method_var.get() == "Parametric"
    assert posthoc_offer(dialog) == (["Holm", "Bonferroni"], "Holm")
    dialog._paired_var.set(False)
    dialog._sync_test_choices()
    assert dialog._method_var.get() == "Parametric, unequal SD"
    dialog._paired_var.set(True)
    dialog._sync_test_choices()
    result = submit(dialog)
    assert result.paired is True
    assert result.stats_method is StatsMethod.WELCH


def test_reset_returns_the_test_to_auto(selection_dialog, tmp_path):
    dialog = selection_dialog
    three_groups(dialog)
    dialog._method_var.set("Nonparametric")
    dialog._paired_var.set(True)
    dialog._sync_test_choices()
    with patch("xstars.config.DEFAULT_SETTINGS_PATH", tmp_path / "settings.json"):
        dialog._on_reset()
    assert dialog._method_var.get() == "Auto"
    assert dialog._paired_var.get() is False
    assert dialog._posthoc_var.get() == "Dunnett T3"


@pytest.mark.parametrize("method", ["Auto", "Parametric, unequal SD",
                                    "Parametric, equal SD", "Nonparametric"])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("compare", ["All pairwise", "Control"])
def test_every_offered_choice_runs(selection_dialog, method, paired, compare):
    """Whatever the dialog offers, the engine accepts."""
    import pandas as pd

    from xstars.stats_engine import StatsEngine

    dialog = selection_dialog
    three_groups(dialog)
    dialog._control_combo.set(compare)
    dialog._on_comparison_picked()
    dialog._paired_var.set(paired)
    dialog._method_var.set(method)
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
