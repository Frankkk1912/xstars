"""The last analysis from the settings window, which Quick Run repeats.

Quick Run is for a series of the same experiment: it repeats the whole last
analysis, including the preset's control, blank and reference, so every plate
is processed the same way. A setting that names a group the new selection does
not have stops the run instead of being guessed. The theme comes from the
saved settings, so a theme picked on the ribbon afterwards still applies.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, fields
from enum import Enum
from pathlib import Path

from .config import ExperimentPreset, PrismConfig, ViabilityReadout

LAST_RUN_PATH = Path.home() / ".xstars" / "last_run.json"

# Not repeated: a file export, objects that only live for one run, and the
# look and analysis rules, which belong to a saved figure: a new figure or
# Quick Run gets the current ones.
_NOT_SAVED = frozenset({
    "export_path", "ic50_fit_info", "elisa_fit_result", "look_version", "analysis_version",
})
# Set from the ribbon as well as the settings window; the newest choice wins.
_THEME_FIELDS = (
    "journal_preset", "base_theme", "palette_preset", "journal_palette", "palette",
    "figure_style", "frame", "figure_size",
)
_PRESET_NAMES = {
    ExperimentPreset.NONE: "no preset",
    ExperimentPreset.WB: "Western blot",
    ExperimentPreset.QPCR: "qPCR",
    ExperimentPreset.CCK8: "Viability / inhibition",
    ExperimentPreset.LDH: "LDH cytotoxicity",
    ExperimentPreset.LUCIFERASE: "Dual luciferase",
    ExperimentPreset.MIGRATION: "Migration / invasion / colony",
    ExperimentPreset.SUPERPLOT: "IF / IHC SuperPlot",
}
# Presets that divide by a control column
_CONTROL_PRESETS = (
    ExperimentPreset.WB, ExperimentPreset.QPCR, ExperimentPreset.CCK8,
    ExperimentPreset.LDH, ExperimentPreset.LUCIFERASE, ExperimentPreset.MIGRATION,
)


@dataclass
class LastRun:
    config: PrismConfig
    groups: list[str]
    labeled: bool


def save_last_run(
    config: PrismConfig,
    groups: Sequence[str],
    labeled: bool,
    path: Path | None = None,
) -> None:
    """Record an analysis started from the settings window."""
    if config.experiment_preset is ExperimentPreset.ELISA:
        return  # ELISA needs a new standard curve for every plate.
    settings = {}
    for item in fields(PrismConfig):
        if item.name in _NOT_SAVED:
            continue
        value = getattr(config, item.name)
        settings[item.name] = value.value if isinstance(value, Enum) else value
    record = {"settings": settings, "groups": list(groups), "labeled": labeled}
    path = path or LAST_RUN_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


def load_last_run(path: Path | None = None) -> LastRun | None:
    """The recorded analysis, or None when there is none or it is unreadable."""
    path = path or LAST_RUN_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        settings = raw["settings"]
        defaults = PrismConfig()
        kwargs = {}
        for item in fields(PrismConfig):
            if item.name in _NOT_SAVED or item.name not in settings:
                continue
            value = settings[item.name]
            default = getattr(defaults, item.name)
            if isinstance(default, Enum):
                try:
                    value = type(default)(value)
                except ValueError:
                    value = default
            kwargs[item.name] = value
        return LastRun(
            PrismConfig(**kwargs),
            [str(group) for group in raw.get("groups", [])],
            bool(raw.get("labeled", False)),
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def repeats_grouped_chart(path: Path | None = None) -> bool:
    """Whether Quick Run repeats a grouped chart.

    A grouped chart reads a first column of numbers as its cluster names, so
    such a selection is read that way before it is compared with the last run.
    """
    last = load_last_run(path)
    return last is not None and last.config.grouped_chart


def clear_last_run(path: Path | None = None) -> None:
    (path or LAST_RUN_PATH).unlink(missing_ok=True)


def describe(config: PrismConfig) -> str:
    """What Quick Run repeats, for the status bar."""
    preset = config.experiment_preset
    parts = [_PRESET_NAMES.get(preset, preset.value)]
    if preset is ExperimentPreset.LDH:
        parts.append(f"spontaneous {config.preset_control_group or 'first column'}")
        parts.append(f"maximum {config.preset_max_group}")
    elif preset in _CONTROL_PRESETS:
        parts.append(f"control {config.preset_control_group or 'first column'}")
    if preset is ExperimentPreset.MIGRATION:
        parts.append(config.preset_count_readout.value)
    if preset is ExperimentPreset.CCK8:
        parts.append(f"blank {config.preset_blank_group or 'none'}")
        if config.preset_readout is ViabilityReadout.INHIBITION:
            parts.append("inhibition")
    if preset is ExperimentPreset.QPCR and not config.preset_has_reference:
        parts.append("raw Ct" if config.preset_input_format == "raw_ct" else "ΔCt")
    if config.grouped_chart:
        parts.append("grouped chart")
    if config.control_group:
        parts.append(f"compared with {config.control_group}")
    return ", ".join(parts)


def quick_status(message: str, summary: str) -> str:
    """Status text that says what Quick Run repeated."""
    if not summary:
        return message
    return message.replace("XSTARS:", f"XSTARS Quick Run ({summary}):", 1)


def quick_run_config(
    groups: Sequence[str],
    labels: Sequence[str] | None,
    path: Path | None = None,
) -> tuple[PrismConfig, str]:
    """Settings for Quick Run and what it repeats ("" for a plain analysis).

    Raises ``ValueError`` when the selection does not fit the last analysis.
    """
    saved = PrismConfig.load()
    last = load_last_run(path)
    if last is None:
        saved.experiment_preset = ExperimentPreset.NONE
        return saved, ""

    config = last.config
    for name in _THEME_FIELDS:
        setattr(config, name, getattr(saved, name))
    summary = describe(config)

    def stop(reason: str) -> ValueError:
        return ValueError(
            f"Quick Run repeats the last analysis ({summary}). {reason} "
            "Use Run Analysis to choose new settings."
        )

    preset = config.experiment_preset
    needed = []
    if preset in _CONTROL_PRESETS:
        needed.append(config.preset_control_group)
    if preset in (ExperimentPreset.CCK8, ExperimentPreset.LDH):
        needed.append(config.preset_blank_group)
    if preset is ExperimentPreset.LDH:
        needed.append(config.preset_max_group)
    needed.append(config.control_group or "")
    for name in needed:
        if name and name not in groups:
            raise stop(f"This selection has no group '{name}'.")

    if preset in (ExperimentPreset.WB, ExperimentPreset.QPCR) and config.preset_has_reference:
        labeled = labels is not None
        if last.labeled and not labeled:
            raise stop("That analysis had protein or gene names in the first column; "
                       "this selection has none.")
        if labeled and not last.labeled:
            raise stop("This selection has protein or gene names in the first column; "
                       "that analysis had target rows above reference rows.")
        chosen = (
            config.preset_reference_protein
            if preset is ExperimentPreset.WB
            else config.preset_reference_gene
        )
        if labeled and chosen and chosen not in {str(label) for label in labels}:
            raise stop(f"This selection has no rows named '{chosen}'.")
    return config, summary
