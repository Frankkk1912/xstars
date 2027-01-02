"""Every Ribbon control runs a VBA callback that exists and a command Python has."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from xstars.application.contracts import Command
from xstars.figure_settings import FIGURE_COMMANDS

RIBBON = Path(__file__).resolve().parents[1] / "ribbon"
NS = {"ui": "http://schemas.microsoft.com/office/2009/07/customui"}
MODULES = (
    "ribbon_callbacks.bas",
    "ribbon_callbacks_installed.bas",
    "ribbon_callbacks_standalone.bas",
)


def _controls() -> list[ET.Element]:
    root = ET.parse(RIBBON / "customUI14.xml").getroot()
    return [node for node in root.iter() if node.get("onAction")]


def _subs(module: str) -> set[str]:
    source = (RIBBON / module).read_text(encoding="utf-8")
    return set(re.findall(r"^Sub (\w+)\(control As IRibbonControl\)", source, re.M))


@pytest.mark.parametrize("module", MODULES)
def test_every_ribbon_action_has_a_callback(module):
    subs = _subs(module)
    actions = {node.get("onAction").removeprefix("RibbonCallbacks.") for node in _controls()}
    assert actions <= subs, actions - subs


@pytest.mark.parametrize("module", MODULES[1:])  # the Windows add-in and workbook
def test_the_tab_hides_itself_in_wps(module):
    root = ET.parse(RIBBON / "customUI14.xml").getroot()
    tab = root.find(".//ui:tab", NS)
    assert tab.get("getVisible") == "RibbonCallbacks.TabVisible"
    source = (RIBBON / module).read_text(encoding="utf-8")
    assert re.search(r"^Sub TabVisible\(control As IRibbonControl, ByRef returnedVal\)", source, re.MULTILINE)
    assert '"WPS Office", vbTextCompare' in source


def test_figure_menu_items_are_the_figure_commands():
    ids = [node.get("id") for node in _controls() if node.get("onAction").endswith(".SetFigure")]
    # Data Check, BCA, Protocols and the More presets menu run by id through the
    # same callback (no new VBA in the add-ins).
    for tool in ("run_bca", "run_ldh", "run_luciferase", "run_migration",
                 "run_superplot", "run_survival", "run_data_check", "run_protocols"):
        assert tool in ids
        ids.remove(tool)
    assert ids == list(FIGURE_COMMANDS)
    for command in ids:
        assert Command(command).value == command  # and the WPS worker
        assert re.fullmatch(r"[a-z_]+", command)  # safe inside the RunPython string


def test_figure_commands_have_exe_entry_points():
    pytest.importorskip("xlwings")  # xstars.main needs it; the Linux core job has none
    from xstars import main

    for command in FIGURE_COMMANDS:
        assert callable(getattr(main, command))  # xstars.exe runs it by name


def test_superplot_is_a_top_level_preset_button():
    root = ET.parse(RIBBON / "customUI14.xml").getroot()
    group = root.find(".//ui:group[@id='grpPresets']", NS)
    ids = [node.get("id") for node in group]
    assert ids == ["btnWB", "btnQPCR", "btnCCK8", "btnELISA", "run_superplot", "mnuMorePresets"]
    button = group.find("ui:button[@id='run_superplot']", NS)
    assert button.get("label") == "SuperPlot"
    assert button.get("size") == "large"
    assert button.get("onAction") == "RibbonCallbacks.SetFigure"
    menu = group.find("ui:menu[@id='mnuMorePresets']", NS)
    assert "run_superplot" not in [node.get("id") for node in menu]
    assert "SuperPlot" not in (menu.get("screentip") or "")


def test_more_presets_menu_runs_bca_and_the_three_presets():
    root = ET.parse(RIBBON / "customUI14.xml").getroot()
    menu = root.find(".//ui:menu[@id='mnuMorePresets']", NS)
    assert menu is not None and menu.get("size") == "large"
    ids = [node.get("id") for node in menu]
    assert ids == ["run_bca", "run_ldh", "run_luciferase", "run_migration", "run_survival"]
    for command in ids:
        assert Command(command).value == command  # the WPS worker knows it


def test_more_presets_have_exe_and_runpython_entry_points():
    pytest.importorskip("xlwings")
    from unittest import mock

    from xstars import main

    for command in ("run_bca", "run_ldh", "run_luciferase", "run_migration", "run_superplot", "run_survival"):
        assert callable(getattr(main, command))  # xstars.exe runs it by name
        with mock.patch.object(main, command) as run:  # the dev add-in's RunPython
            main.run_figure_setting(command)
        run.assert_called_once_with()


def test_old_theme_menus_are_gone():
    ids = {node.get("id") for node in _controls()}
    assert not ids & {"btnThemeClassic", "btnThemeNature", "btnJPalNature", "btnPaletteDeep"}


def test_figure_settings_change_only_their_fields():
    from xstars.config import FigureSize, FigureStyle, JournalPalette, PalettePreset, PrismConfig
    from xstars.figure_settings import apply_figure_setting
    from xstars.styles import get_palette

    config = PrismConfig()
    before = config.to_dict()
    assert apply_figure_setting("run_set_style_solid", config) == "XSTARS: Style set to Solid"
    apply_figure_setting("run_set_frame_on", config)
    apply_figure_setting("run_set_size_slides", config)
    apply_figure_setting("run_set_figure_palette_nature", config)
    assert config.figure_style is FigureStyle.SOLID
    assert config.frame is True
    assert config.figure_size is FigureSize.SLIDES
    assert config.journal_palette is JournalPalette.NATURE
    assert config.palette_preset is PalettePreset.DEFAULT
    assert config.palette == get_palette(PalettePreset.DEFAULT, JournalPalette.NATURE)
    after = config.to_dict()
    changed = {k for k in before if before[k] != after[k]}
    assert changed == {"figure_style", "frame", "figure_size", "journal_palette", "palette"}
    with pytest.raises(ValueError):
        apply_figure_setting("run_set_theme_nature", config)


def test_quick_run_takes_the_figure_settings_from_the_ribbon(tmp_path, monkeypatch):
    from xstars import config as config_module
    from xstars.config import FigureSize, PrismConfig
    from xstars.figure_settings import apply_figure_setting
    from xstars.last_run import quick_run_config, save_last_run

    settings = tmp_path / "settings.json"
    monkeypatch.setattr(config_module, "DEFAULT_SETTINGS_PATH", settings)
    last = tmp_path / "last_run.json"
    save_last_run(PrismConfig(), ["A", "B"], False, path=last)
    saved = PrismConfig()
    apply_figure_setting("run_set_size_paper", saved)
    saved.save(settings)
    config, _ = quick_run_config(["A", "B"], None, path=last)
    assert config.figure_size is FigureSize.PAPER
