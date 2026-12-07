"""The ribbon's Figure menus: style, frame, size and palette (from 1.6).

Each menu item is one command, named after the ribbon control that runs it,
so the add-ins pass the control's id through unchanged. A choice is saved at
once and used by the next Run Analysis and Quick Run, the same as choosing it
in the settings window.
"""

from __future__ import annotations

from typing import Any

from .config import (
    FIGURE_PALETTES,
    PALETTE_LABELS,
    FigureSize,
    FigureStyle,
    JournalPalette,
    PalettePreset,
    PrismConfig,
)


def _palette_fields(palette: JournalPalette) -> dict[str, Any]:
    from .styles import get_palette

    return {
        "journal_palette": palette,
        "palette_preset": PalettePreset.DEFAULT,
        "palette": get_palette(PalettePreset.DEFAULT, palette),
    }


_STYLE_LABELS = {FigureStyle.TINT: "Tint", FigureStyle.OPEN: "Open", FigureStyle.SOLID: "Solid"}
_SIZE_LABELS = {
    FigureSize.PAPER: "Paper", FigureSize.STANDARD: "Standard", FigureSize.SLIDES: "Slides",
}

# command -> (status bar text, fields to set)
_CHOICES: dict[str, tuple[str, dict[str, Any]]] = {}
for _style, _label in _STYLE_LABELS.items():
    _CHOICES[f"run_set_style_{_style.value}"] = (
        f"Style set to {_label}", {"figure_style": _style},
    )
_CHOICES["run_set_frame_on"] = ("Frame on", {"frame": True})
_CHOICES["run_set_frame_off"] = ("Frame off", {"frame": False})
for _size, _label in _SIZE_LABELS.items():
    _CHOICES[f"run_set_size_{_size.value}"] = (
        f"Size set to {_label}", {"figure_size": _size},
    )
for _palette in FIGURE_PALETTES:
    _CHOICES[f"run_set_figure_palette_{_palette.value}"] = (
        f"Palette set to {PALETTE_LABELS[_palette]}", {"palette": _palette},
    )

FIGURE_COMMANDS: tuple[str, ...] = tuple(_CHOICES)


def apply_figure_setting(command: str, config: PrismConfig) -> str:
    """Set the choice *command* names on *config*; return the status text.

    Raises ``ValueError`` for a name that is not a Figure menu item.
    """
    try:
        label, values = _CHOICES[command]
    except KeyError:
        raise ValueError(f"Unknown Figure setting: {command}") from None
    for name, value in values.items():
        if name == "palette":
            for field_name, field_value in _palette_fields(value).items():
                setattr(config, field_name, field_value)
        else:
            setattr(config, name, value)
    return f"XSTARS: {label}"
