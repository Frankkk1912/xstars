"""Single-job WPS analysis worker.

The broker writes one validated request into a controlled job directory and
launches this module in a child process.  Any Tk dialog is created on the
worker's main thread; the HTTP server never imports or creates GUI objects.
"""

from __future__ import annotations

import json
import os
import queue
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import fields
from enum import Enum
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from ..config import (
    BaseTheme,
    ExperimentPreset,
    JournalPalette,
    JournalPreset,
    PalettePreset,
    PrismConfig,
)
from ..data_handler import DataHandler
from .. import integrity
from ..data_type import frame_looks_ordinal
from ..error_log import log_error
from ..figure_settings import FIGURE_COMMANDS, apply_figure_setting
from ..last_run import clear_last_run, quick_run_config, quick_status, repeats_grouped_chart
from ..plot_engine import export_figure
from ..styles import get_palette
from .analysis import (
    AnalysisResult,
    LabeledAnalysisResult,
    StandardCurveResult,
    analyze_selection,
    analyze_survival_selection,
    elisa_selections,
    fill_preset_groups,
    first_column_as_labels,
    guess_preset_control,
    prepare_elisa_standard,
    reshape_selection,
    split_selection_labels,
    standard_curve_selection,
    transform_selection,
    validate_dialog_frame,
)
from .contracts import (
    SCHEMA_VERSION,
    Artifact,
    ArtifactFormat,
    Command,
    ContractError,
    ErrorCode,
    SelectionPayload,
    StandardCurveOptions,
    TableWriteback,
    TransformOptions,
    WritebackPlan,
    cell_to_a1,
    parse_cell,
)

MAX_REQUEST_BYTES = 1_048_576


class WorkerCancelled(Exception):
    """Raised when either the caller or a GUI dialog cancels a job."""


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Durably replace *path* with JSON without exposing a partial result."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _controlled_paths(request_path: Path, result_path: Path) -> tuple[Path, Path]:
    if not request_path.is_absolute() or not result_path.is_absolute():
        raise ValueError(
            "request and result paths must be absolute and share a job directory"
        )
    request = request_path.resolve(strict=False)
    result = result_path.resolve(strict=False)
    if request.parent != result.parent:
        raise ValueError(
            "request and result paths must be absolute and share a job directory"
        )
    if request == result:
        raise ValueError("request and result paths must differ")
    return request, result


def _read_request(path: Path) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ValueError(f"request file is unavailable: {exc}") from exc
    if size > MAX_REQUEST_BYTES:
        raise ContractError(ErrorCode.PAYLOAD_TOO_LARGE, "worker request is too large")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"worker request is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("worker request must be an object")
    return payload


def _cancel_path(request: Mapping[str, Any], job_directory: Path) -> Path:
    raw = request.get("cancelPath")
    if not isinstance(raw, str):
        raise ValueError("cancelPath is required")
    candidate = Path(raw).resolve(strict=False)
    if not candidate.is_absolute() or candidate.parent != job_directory:
        raise ValueError("cancelPath must be inside the controlled job directory")
    return candidate


def _check_cancelled(cancel_path: Path) -> None:
    if cancel_path.exists():
        raise WorkerCancelled("request cancelled")


def _apply_config_overrides(config: PrismConfig, raw: Any) -> PrismConfig:
    if raw is None:
        return config
    if not isinstance(raw, Mapping):
        raise ValueError("config must be an object")
    allowed = {item.name for item in fields(PrismConfig)} - {
        "export_path",
        "ic50_fit_info",
        "elisa_fit_result",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unsupported config fields: {', '.join(sorted(unknown))}")
    for name, value in raw.items():
        current = getattr(config, name)
        if isinstance(current, Enum):
            try:
                value = type(current)(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid value for config field {name}") from exc
        setattr(config, name, value)
    return config


def _output_start_cell(selection: SelectionPayload) -> str:
    first = selection.address.split(":", 1)[0]
    start_row, start_column = parse_cell(first)
    return cell_to_a1(start_row + len(selection.values) + 2, start_column)


def _require_main_thread_dialog() -> None:
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Tkinter dialogs must run on the worker main thread")


def request_interaction(job_directory: Path, prompt: str) -> str:
    """Publish a single, generation-tagged selection request in the job directory."""
    interaction_id = secrets.token_hex(16)
    (job_directory / "interaction_response.json").unlink(missing_ok=True)
    atomic_write_json(job_directory / "interaction_request.json",
                      {"id": interaction_id, "prompt": prompt})
    return interaction_id


def wait_interaction(job_directory: Path, interaction_id: str, cancel_path: Path,
                     timeout: float = 120.0) -> SelectionPayload | None:
    deadline = time.monotonic() + timeout
    response_path = job_directory / "interaction_response.json"
    try:
        while True:
            _check_cancelled(cancel_path)
            if response_path.exists():
                response = json.loads(response_path.read_text(encoding="utf-8"))
                if response.get("id") == interaction_id:
                    raw = response.get("selection")
                    return SelectionPayload.from_dict(raw) if raw is not None else None
            # Check the response once more on the iteration after the deadline.
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.05)
    finally:
        (job_directory / "interaction_request.json").unlink(missing_ok=True)
        response_path.unlink(missing_ok=True)


def _wait_dialog_interaction(root, job_directory: Path, cancel_path: Path):
    """Only file I/O runs off-thread; Tk polling and completion stay on the main thread."""
    import tkinter as tk
    interaction_id = request_interaction(job_directory, "请选择含表头的连续数据区域")
    results: queue.Queue = queue.Queue()
    done = tk.BooleanVar(master=root, value=False)
    poll_id = None

    def wait():
        try:
            results.put(wait_interaction(job_directory, interaction_id, cancel_path))
        except Exception as exc:
            results.put(exc)

    def poll():
        nonlocal poll_id
        poll_id = None
        if not results.empty():
            done.set(True)
        else:
            poll_id = root.after(50, poll)

    def destroyed(event):
        if event.widget is root:
            if poll_id is not None:
                root.after_cancel(poll_id)
            cancel_path.touch()
            done.set(True)

    binding = root.bind("<Destroy>", destroyed, add="+")
    threading.Thread(target=wait, daemon=True).start()
    poll_id = root.after(0, poll)
    try:
        root.wait_variable(done)
        _check_cancelled(cancel_path)
        result = results.get()
        if isinstance(result, Exception):
            raise result
        return result
    finally:
        try:
            if poll_id is not None:
                root.after_cancel(poll_id)
            root.unbind("<Destroy>", binding)
        except tk.TclError:
            pass  # The root may already have been destroyed by dialog Cancel.


def _dialog_config(
    selection: SelectionPayload | None, base_config: PrismConfig, *,
    job_directory: Path | None = None, cancel_path: Path | None = None,
    interaction_enabled: bool = True,
) -> PrismConfig | tuple[PrismConfig, SelectionPayload]:
    """Show settings and return the exact payload used by the analysis."""
    _require_main_thread_dialog()
    from ..ui_dialog import SelectionSummary, SettingsDialog  # GUI stays worker-only.

    def summary(payload):
        from ..superplot import dialog_preview, looks_like_superplot_selection

        rows = [list(row) for row in payload.values]
        names = [str(cell).strip() if cell is not None else "" for cell in rows[0]]
        use_superplot = (
            base_config.experiment_preset is ExperimentPreset.SUPERPLOT
            or looks_like_superplot_selection(rows, base_config)
        )
        if use_superplot:
            groups, sizes, nested, layout, _parsed = dialog_preview(rows, base_config)
            return SelectionSummary(
                groups, sizes,
                f"{payload.sheet}!{payload.address}",
                False, payload,
                raw_rows=rows, nested_suggested=nested,
                column_names=names, table_layout=layout,
            )
        labels, frame = split_selection_labels(payload)
        validate_dialog_frame(frame)

        def view(names, values, has_label_column):
            return SelectionSummary(DataHandler.group_names(values),
                                    DataHandler.group_sizes(values),
                                    f"{payload.sheet}!{payload.address}",
                                    has_label_column, payload,
                                    row_labels=[] if names is None else list(names),
                                    looks_ordinal=frame_looks_ordinal(values),
                                    raw_rows=rows, column_names=names)

        shown = view(labels, frame, labels is not None)
        if labels is None:
            # Numbers in the first column can name the clusters of a grouped chart.
            names, values = first_column_as_labels(frame)
            if names is not None:
                shown.numeric_clusters = view(names, values, False)
        return shown

    initial = summary(selection) if selection is not None else None

    def provider():
        if job_directory is None or cancel_path is None:
            return None
        try:
            payload = _wait_dialog_interaction(dialog._root, job_directory, cancel_path)
        except WorkerCancelled:
            if not dialog._closed:
                dialog._root.after_idle(dialog._on_cancel)
            return None
        return summary(payload) if payload is not None else None

    dialog = SettingsDialog(
        initial.group_names if initial else [], initial.group_sizes if initial else {},
        base_config=base_config, hide_file_export=True,
        selection_label=initial.label if initial else None,
        request_selection=provider if interaction_enabled or selection is None else None,
        row_labels=initial.row_labels if initial else None,
        looks_ordinal=initial.looks_ordinal if initial else False,
        numeric_clusters=initial.numeric_clusters if initial else None,
        raw_rows=initial.raw_rows if initial else (
            [list(row) for row in selection.values] if selection is not None else None
        ),
        nested_suggested=initial.nested_suggested if initial else False,
        column_names=initial.column_names if initial else None,
        table_layout=initial.table_layout if initial else "",
    )
    dialog.selected_payload = selection
    chosen = dialog.show()
    if chosen is None or dialog.selected_payload is None:
        raise WorkerCancelled("settings dialog cancelled")
    chosen.export_path = ""
    chosen._convert_long_table = bool(getattr(dialog, "convert_long_table", False))
    return (chosen, dialog.selected_payload) if job_directory is not None else chosen


def _transform_dialog(
    selection: SelectionPayload, base_config: PrismConfig
) -> tuple[PrismConfig, TransformOptions]:
    _require_main_thread_dialog()
    try:
        labels, frame = split_selection_labels(selection)
    except (TypeError, ValueError):
        # Only a reshape can read it (two columns with one name, say); the
        # presets report the problem if they are chosen.
        import pandas as pd

        labels, frame = None, pd.DataFrame()
    from ..ui_dialog import TransformOnlyDialog

    groups = DataHandler.group_names(frame)
    if not base_config.preset_control_group and groups:
        base_config.preset_control_group = guess_preset_control(
            base_config.experiment_preset, groups)
    if labels is not None:
        base_config.preset_has_reference = True
    chosen = TransformOnlyDialog(
        groups,
        DataHandler.group_sizes(frame),
        base_config=base_config,
        table=selection.values,
    ).show()
    if chosen is None:
        raise WorkerCancelled("transform dialog cancelled")
    return chosen, TransformOptions(
        bool(getattr(chosen, "_include_stats", False)),
        reshape=getattr(chosen, "_reshape", None),
    )


def _bca_dialog(selection: SelectionPayload, _config: PrismConfig) -> tuple[Any, bool, Any]:
    """The BCA tool's window: (fit, True, loading protocol)."""
    _require_main_thread_dialog()
    from ..tools.bca_dialog import BCADialog
    from ..tools.standard_curve import wide_to_conc_od

    frame = DataHandler.from_selection_payload(selection)
    conc, od = wide_to_conc_od(frame)
    chosen = BCADialog(
        conc, od, DataHandler.group_names(frame), DataHandler.group_sizes(frame)
    ).show()
    if chosen is None or chosen.fit_result is None:
        raise WorkerCancelled("BCA dialog cancelled")
    return chosen.fit_result, True, chosen.loading


def _protocols_dialog() -> None:
    """The Protocols window; it saves its own changes."""
    _require_main_thread_dialog()
    from ..tools.protocols_dialog import ProtocolsDialog

    ProtocolsDialog().show()


def _standard_curve_dialog(
    selection: SelectionPayload, _config: PrismConfig
) -> tuple[Any, bool]:
    _require_main_thread_dialog()
    from ..tools.standard_curve import wide_to_conc_od
    from ..tools.standard_curve_dialog import StandardCurveDialog

    frame = DataHandler.from_selection_payload(selection)
    conc, od = wide_to_conc_od(frame)
    chosen = StandardCurveDialog(
        conc,
        od,
        DataHandler.group_names(frame),
        DataHandler.group_sizes(frame),
    ).show()
    if chosen is None or chosen.fit_result is None:
        raise WorkerCancelled("standard curve dialog cancelled")
    return chosen.fit_result, bool(chosen.back_calculate)


_EXPORT_FILETYPES: dict[str, list[tuple[str, str]]] = {
    "png": [("PNG Image", "*.png"), ("All Files", "*.*")],
    "tiff": [("TIFF Image", "*.tiff;*.tif"), ("All Files", "*.*")],
    "jpg": [("JPEG Image", "*.jpg;*.jpeg"), ("All Files", "*.*")],
    "pdf": [("PDF Document", "*.pdf"), ("All Files", "*.*")],
}
_EXPORT_DEFAULT_EXT: dict[str, str] = {
    "png": ".png",
    "tiff": ".tiff",
    "jpg": ".jpg",
    "pdf": ".pdf",
}


def _ask_export_path(
    image_format: str,
    default_stem: str,
    *,
    exports_root: Path | None = None,
    _dialog_fn: Any = None,
) -> Path | None:
    """Open a native Tk save-as dialog and return the chosen absolute path.

    Returns *None* when the user cancels.  The path is not validated here
    beyond asserting it is non-empty (Tkinter already enforces an absolute
    path on Windows).

    *_dialog_fn* is injected in tests to avoid opening a real window.
    """
    _require_main_thread_dialog()
    root_dir = (
        (exports_root or Path.home() / ".xstars" / "exports")
        .expanduser()
        .resolve(strict=False)
    )
    root_dir.mkdir(parents=True, exist_ok=True)
    default_name = f"{default_stem}{_EXPORT_DEFAULT_EXT[image_format]}"
    filetypes = _EXPORT_FILETYPES[image_format]
    if _dialog_fn is None:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)

            def _real_dialog() -> str:
                return filedialog.asksaveasfilename(
                    parent=root,
                    title="Save Export As",
                    initialdir=str(root_dir),
                    initialfile=default_name,
                    defaultextension=_EXPORT_DEFAULT_EXT[image_format],
                    filetypes=filetypes,
                )

            chosen = _real_dialog()
            root.destroy()
        except Exception:  # Tk unavailable — caller handles None
            return None
    else:
        chosen = _dialog_fn(
            initialdir=str(root_dir),
            initialfile=default_name,
            defaultextension=_EXPORT_DEFAULT_EXT[image_format],
            filetypes=filetypes,
        )
    if not chosen:
        return None
    return Path(chosen)


def _survival_dialog(
    selection: SelectionPayload | None, base_config: PrismConfig, *,
    job_directory: Path | None = None, cancel_path: Path | None = None,
    interaction_enabled: bool = True,
) -> tuple[PrismConfig, SelectionPayload]:
    """Show the survival settings and return the table that was analysed."""
    _require_main_thread_dialog()
    from ..survival_dialog import SurvivalDialog

    if selection is None:
        if job_directory is None or cancel_path is None or not interaction_enabled:
            raise WorkerCancelled("no data selection")
        interaction_id = request_interaction(job_directory, "请选择生存分析表（含表头）")
        selection = wait_interaction(job_directory, interaction_id, cancel_path)
        if selection is None:
            raise WorkerCancelled("no data selection")
    dialog = SurvivalDialog(
        selection.values, base_config=base_config,
        selection_label=f"{selection.sheet}!{selection.address}",
    )
    chosen = dialog.show()
    if chosen is None:
        raise WorkerCancelled("survival dialog cancelled")
    chosen.export_path = ""
    return chosen, selection


def _elisa_dialog(
    selection: SelectionPayload, base_config: PrismConfig
) -> tuple[PrismConfig, Any, bool]:
    _require_main_thread_dialog()
    from ..presets.elisa_dialog import ELISADialog

    _frame, conc, od = prepare_elisa_standard(selection)
    chosen = ELISADialog(conc, od, base_config=base_config).show()
    if chosen is None or chosen.fit_result is None:
        raise WorkerCancelled("ELISA dialog cancelled")
    config = chosen.config or base_config
    return config, chosen.fit_result, bool(chosen.show_fit_curve)


_SELECTION_COMMANDS = {
    Command.RUN,
    Command.QUICK,
    Command.WB,
    Command.QPCR,
    Command.CCK8,
    Command.LDH,
    Command.LUCIFERASE,
    Command.MIGRATION,
    Command.SUPERPLOT,
    Command.SURVIVAL,
    Command.TRANSFORM_ONLY,
    Command.STANDARD_CURVE,
    Command.BCA,
    Command.ELISA,
}
_CURVE_COMMANDS = {Command.STANDARD_CURVE, Command.BCA}
_DIALOG_COMMANDS = {
    Command.RUN,
    Command.WB,
    Command.QPCR,
    Command.CCK8,
    Command.LDH,
    Command.LUCIFERASE,
    Command.MIGRATION,
    Command.SUPERPLOT,
    Command.SURVIVAL,
}
_PRESET_COMMANDS = {
    Command.WB: ExperimentPreset.WB,
    Command.QPCR: ExperimentPreset.QPCR,
    Command.CCK8: ExperimentPreset.CCK8,
    Command.LDH: ExperimentPreset.LDH,
    Command.LUCIFERASE: ExperimentPreset.LUCIFERASE,
    Command.MIGRATION: ExperimentPreset.MIGRATION,
    Command.SUPERPLOT: ExperimentPreset.SUPERPLOT,
}
_SETTING_VALUES: dict[Command, tuple[str, Enum]] = {
    Command.BASE_THEME_CLASSIC: ("base_theme", BaseTheme.CLASSIC),
    Command.BASE_THEME_BW: ("base_theme", BaseTheme.BW),
    Command.BASE_THEME_MINIMAL: ("base_theme", BaseTheme.MINIMAL),
    Command.BASE_THEME_DARK: ("base_theme", BaseTheme.DARK),
    Command.THEME_NONE: ("journal_preset", JournalPreset.NONE),
    Command.THEME_NATURE: ("journal_preset", JournalPreset.NATURE),
    Command.THEME_SCIENCE: ("journal_preset", JournalPreset.SCIENCE),
    Command.THEME_CELL: ("journal_preset", JournalPreset.CELL),
    Command.THEME_LANCET: ("journal_preset", JournalPreset.LANCET),
    Command.THEME_NEJM: ("journal_preset", JournalPreset.NEJM),
    Command.THEME_JAMA: ("journal_preset", JournalPreset.JAMA),
    Command.THEME_BMJ: ("journal_preset", JournalPreset.BMJ),
    Command.JOURNAL_PALETTE_DEFAULT: ("journal_palette", JournalPalette.DEFAULT),
    Command.JOURNAL_PALETTE_NATURE: ("journal_palette", JournalPalette.NATURE),
    Command.JOURNAL_PALETTE_SCIENCE: ("journal_palette", JournalPalette.SCIENCE),
    Command.JOURNAL_PALETTE_CELL: ("journal_palette", JournalPalette.CELL),
    Command.JOURNAL_PALETTE_LANCET: ("journal_palette", JournalPalette.LANCET),
    Command.JOURNAL_PALETTE_NEJM: ("journal_palette", JournalPalette.NEJM),
    Command.JOURNAL_PALETTE_JAMA: ("journal_palette", JournalPalette.JAMA),
    Command.JOURNAL_PALETTE_BMJ: ("journal_palette", JournalPalette.BMJ),
    Command.PALETTE_DEFAULT: ("palette_preset", PalettePreset.DEFAULT),
    Command.PALETTE_COLORBLIND: ("palette_preset", PalettePreset.COLORBLIND),
    Command.PALETTE_VIBRANT: ("palette_preset", PalettePreset.VIBRANT),
    Command.PALETTE_PASTEL: ("palette_preset", PalettePreset.PASTEL),
    Command.PALETTE_DEEP: ("palette_preset", PalettePreset.DEEP),
    Command.PALETTE_MUTED: ("palette_preset", PalettePreset.MUTED),
}


def _success(command: Command, plan: WritebackPlan, **extra: Any) -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "ok": True,
        "status": "ok",
        "command": command.value,
        "writebackPlan": plan.to_dict(),
        **extra,
    }


def _execute_setting(command: Command, config: PrismConfig) -> dict[str, Any]:
    if command is Command.RESET_SETTINGS:
        from ..config import DEFAULT_SETTINGS_PATH

        DEFAULT_SETTINGS_PATH.unlink(missing_ok=True)
        clear_last_run()
        return _success(
            command, WritebackPlan(status_message="XSTARS: Settings reset to defaults")
        )
    if command is Command.ABOUT:
        from .. import __version__

        return _success(
            command,
            WritebackPlan(
                status_message=f"XSTARS v{__version__} — offline WPS support"
            ),
        )
    if command.value in FIGURE_COMMANDS:
        message = apply_figure_setting(command.value, config)
        config.save()
        return _success(command, WritebackPlan(status_message=message))
    field_name, value = _SETTING_VALUES[command]
    setattr(config, field_name, value)
    if field_name in {"palette_preset", "journal_palette"}:
        config.palette = get_palette(config.palette_preset, config.journal_palette)
    config.save()
    return _success(
        command, WritebackPlan(status_message=f"XSTARS: {command.value} saved")
    )


def _configure_preset(
    command: Command, selection: SelectionPayload, config: PrismConfig
) -> None:
    preset = _PRESET_COMMANDS.get(command)
    if preset is None:
        return
    config.experiment_preset = preset
    if preset is ExperimentPreset.SUPERPLOT:
        return
    labels, frame = split_selection_labels(selection)
    groups = DataHandler.group_names(frame)
    fill_preset_groups(config, groups)
    if labels is not None and preset in (ExperimentPreset.WB, ExperimentPreset.QPCR):
        config.preset_has_reference = True


def _finalize_analysis(
    command: Command,
    result: AnalysisResult | LabeledAnalysisResult | StandardCurveResult,
    config: PrismConfig,
    artifact_path: Path,
    *,
    renderer: str = "plot_engine",
) -> dict[str, Any]:
    export_module = import_module("xstars.application.export")

    if isinstance(result, LabeledAnalysisResult):
        if len(result.writeback_plan.images) != len(result.target_results):
            raise ValueError("labeled analysis image count does not match targets")
        for index, (target, image) in enumerate(
            zip(result.target_results, result.writeback_plan.images, strict=True),
            start=1,
        ):
            target_artifact = artifact_path.with_stem(f"{artifact_path.stem}_{index}")
            if not target_artifact.is_file():
                export_figure(target.figure, str(target_artifact), config.export_dpi)
            picture_id = export_module.new_picture_id()
            # Analysis/writeback remains usable; later export reports a stable
            # missing-payload error if this best-effort persistence fails.
            with suppress(Exception):
                export_module.persist_render_payload(
                    picture_id,
                    target.transformed_data,
                    target.render_config,
                    target.figure,
                    renderer=renderer,
                )
            image.picture_id = picture_id
            image.artifact = Artifact(
                path=str(target_artifact),
                format=ArtifactFormat.PNG,
                dpi=config.export_dpi,
            )
            image.source_key = None
        return _success(command, result.writeback_plan)

    if not artifact_path.is_file():
        export_figure(result.figure, str(artifact_path), config.export_dpi)
    picture_id = export_module.new_picture_id()
    frame = (
        result.transformed_data
        if isinstance(result, AnalysisResult)
        else result.standard_data
    )
    figure_sources = (
        result.figure_sources
        if isinstance(result, AnalysisResult)
        else {"primary_figure": result.figure}
    )
    render_data_sources = (
        result.render_data_sources
        if isinstance(result, AnalysisResult)
        else {"primary_figure": result.standard_data}
    )
    render_configs = (
        result.extra_render_configs if isinstance(result, AnalysisResult) else {}
    )
    for index, image in enumerate(result.writeback_plan.images, start=1):
        source_key = image.source_key or "primary_figure"
        figure = figure_sources.get(source_key)
        if figure is None:
            raise ValueError(f"missing figure source: {source_key}")
        image_artifact = (
            artifact_path
            if index == 1
            else artifact_path.with_stem(f"{artifact_path.stem}_{index}")
        )
        if not image_artifact.is_file():
            export_figure(figure, str(image_artifact), config.export_dpi)
        image_picture_id = picture_id if index == 1 else export_module.new_picture_id()
        image_renderer = (
            "standard_curve" if source_key == "standard_curve_figure" else renderer
        )
        payload_frame = render_data_sources.get(source_key, frame)
        with suppress(Exception):
            export_module.persist_render_payload(
                image_picture_id,
                payload_frame,
                render_configs.get(
                    source_key,
                    result.render_config if isinstance(result, AnalysisResult) else config,
                ),
                figure,
                renderer=image_renderer,
            )
        image.picture_id = image_picture_id
        image.artifact = Artifact(
            path=str(image_artifact),
            format=ArtifactFormat.PNG,
            dpi=config.export_dpi,
        )
        image.source_key = None
    return _success(command, result.writeback_plan)


def execute_request(
    request: Mapping[str, Any],
    job_directory: Path,
    *,
    dialog_config: Callable[
        [SelectionPayload | None, PrismConfig], PrismConfig | tuple[PrismConfig, SelectionPayload]
    ] = _dialog_config,
    transform_dialog: Callable[
        [SelectionPayload, PrismConfig], tuple[PrismConfig, TransformOptions]
    ] = _transform_dialog,
    standard_dialog: Callable[
        [SelectionPayload, PrismConfig], tuple[Any, ...]
    ] = _standard_curve_dialog,
    bca_dialog: Callable[
        [SelectionPayload, PrismConfig], tuple[Any, ...]
    ] = _bca_dialog,
    protocols_dialog: Callable[[], None] = _protocols_dialog,
    elisa_dialog: Callable[
        [SelectionPayload, PrismConfig], tuple[PrismConfig, Any, bool]
    ] = _elisa_dialog,
    survival_dialog: Callable[..., Any] = _survival_dialog,
    ask_export_path: Callable[..., Path | None] | None = None,
) -> dict[str, Any]:
    """Execute one validated WPS command and return JSON-safe output."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("the WPS worker must execute on its main thread")
    if request.get("version") != SCHEMA_VERSION:
        raise ValueError("unsupported worker request version")
    try:
        command = Command(request.get("command"))
    except (TypeError, ValueError) as exc:
        raise ContractError(
            ErrorCode.INVALID_COMMAND, "command is not whitelisted"
        ) from exc
    cancel_path = _cancel_path(request, job_directory)
    _check_cancelled(cancel_path)
    config = _apply_config_overrides(PrismConfig.load(), request.get("config"))

    if (
        command in _SETTING_VALUES
        or command.value in FIGURE_COMMANDS
        or command in {Command.RESET_SETTINGS, Command.ABOUT}
    ):
        return _execute_setting(command, config)
    if command is Command.PROTOCOLS:
        protocols_dialog()
        return _success(command, WritebackPlan(status_message="XSTARS: Protocols closed"))
    if command is Command.DATA_CHECK:
        selection_data = request.get("selection")
        if not isinstance(selection_data, Mapping):
            raise ContractError(ErrorCode.INVALID_SELECTION, "selection must be an object")
        _labels, frame = split_selection_labels(SelectionPayload.from_dict(selection_data))
        DataHandler().validate(frame)
        findings = integrity.check_frame(frame)
        return _success(
            command,
            WritebackPlan(status_message=f"XSTARS: {integrity.summary(findings)}"),
            message=integrity.report(findings),
            findings=[
                {"kind": f.kind, "level": f.level, "groups": list(f.groups),
                 "text": f.text, "rows": list(f.rows)}
                for f in findings
            ],
        )
    if command is Command.EXPORT:
        export_request = request.get("export")
        if not isinstance(export_request, Mapping):
            raise ContractError(ErrorCode.INVALID_REQUEST, "export must be an object")
        export_module = import_module("xstars.application.export")
        image_format_raw = export_request.get("format")
        dpi_raw = export_request.get("dpi")
        # Validate format/dpi up-front so we know the extension before the dialog.
        from .export import validate_export_request as _vex

        image_format_validated, _dpi_validated = _vex(image_format_raw, dpi_raw)
        # Choose a default stem: pictureId (without "XSTARS_" prefix for readability)
        # or timestamp if clipboard path.
        is_clipboard = export_request.get("clipboard") == True  # noqa: E712 — must be the literal True flag, not any truthy value
        picture_id = export_request.get("pictureId")
        if is_clipboard or not isinstance(picture_id, str):
            from datetime import datetime, timezone

            default_stem = f"export_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
        else:
            default_stem = picture_id
        # Open native save-as dialog on the worker main thread.
        _dialog_fn = ask_export_path  # may be a test stub
        fallback_reason: str | None = None
        chosen_path: Path | None
        try:
            chosen_path = _ask_export_path(
                image_format_validated,
                default_stem,
                _dialog_fn=_dialog_fn,
            )
        except Exception as _dlg_exc:  # noqa: BLE001
            # Tk completely unavailable — fall back to auto-naming.
            chosen_path = None
            fallback_reason = f"Tk dialog unavailable: {_dlg_exc}"
        if chosen_path is None and fallback_reason is None:
            # User cancelled the dialog.
            return _success(
                command,
                WritebackPlan(status_message="XSTARS: Export cancelled"),
                export={"cancelled": True},
            )
        if is_clipboard:
            exported = export_module.export_clipboard_image(
                image_format_raw,
                dpi_raw,
                output_path=chosen_path,
            )
        else:
            if not isinstance(picture_id, str):
                raise ContractError(
                    ErrorCode.PAYLOAD_MISSING, "selected Shape has no XSTARS pictureId"
                )
            exported = export_module.render_payload_export(
                picture_id,
                image_format_raw,
                dpi_raw,
                output_path=chosen_path,
                workbook=export_request.get("workbook"),
            )
        if fallback_reason:
            exported["fallback"] = fallback_reason
        return _success(
            command,
            WritebackPlan(status_message=f"XSTARS: Exported to {exported['path']}"),
            export=exported,
        )

    if command not in _SELECTION_COMMANDS:
        raise ContractError(
            ErrorCode.INVALID_COMMAND, f"command is not implemented: {command.value}"
        )
    quick_summary = ""
    selection_data = request.get("selection")
    if selection_data is None and command in _DIALOG_COMMANDS and "selection" not in request:
        selection = None
        if command in _PRESET_COMMANDS:
            config.experiment_preset = _PRESET_COMMANDS[command]
    else:
        if not isinstance(selection_data, Mapping):
            raise ContractError(ErrorCode.INVALID_SELECTION, "selection must be an object")
        selection = SelectionPayload.from_dict(selection_data)
        _configure_preset(command, selection, config)
        if command is Command.QUICK:
            from ..last_run import load_last_run
            from ..superplot import parse_table

            last = load_last_run()
            if last is not None and last.config.experiment_preset is ExperimentPreset.SUPERPLOT:
                table = parse_table(selection.values, last.config)
                config, quick_summary = quick_run_config(table.groups, None)
            else:
                labels, frame = split_selection_labels(selection)
                if labels is None and repeats_grouped_chart():
                    labels, frame = first_column_as_labels(frame)
                config, quick_summary = quick_run_config(DataHandler.group_names(frame), labels)
            config = _apply_config_overrides(config, request.get("config"))
    transform_options = TransformOptions()
    selected_fit = None
    back_calculate_samples = False
    loading = None  # a protein loading protocol (standard curve tool, from 1.8)
    show_fit_curve = False
    stage = request.get("stage")
    if command is Command.SURVIVAL:
        if survival_dialog is _survival_dialog:
            config, selection = _survival_dialog(
                selection, config, job_directory=job_directory,
                cancel_path=cancel_path,
                interaction_enabled=request.get("interactionEnabled", False),
            )
        else:
            chosen = survival_dialog(selection, config)
            if isinstance(chosen, tuple):
                config, selection = chosen
            else:
                config = chosen
        if selection is None:
            raise WorkerCancelled("no data selection")
    elif command in _DIALOG_COMMANDS:
        if dialog_config is _dialog_config:
            chosen = _dialog_config(selection, config, job_directory=job_directory,
                                    cancel_path=cancel_path,
                                    interaction_enabled=request.get("interactionEnabled", False))
        else:
            chosen = dialog_config(selection, config)
        if isinstance(chosen, tuple):
            config, selection = chosen
        else:
            config = chosen
        if selection is None:
            raise WorkerCancelled("no data selection")
    elif command is Command.TRANSFORM_ONLY:
        if selection is None:
            raise WorkerCancelled("no data selection")
        config, transform_options = transform_dialog(selection, config)
    elif command in _CURVE_COMMANDS and stage == "configure":
        if selection is None:
            raise WorkerCancelled("no data selection")
        curve_dialog = bca_dialog if command is Command.BCA else standard_dialog
        selected_fit, back_calculate_samples, *chosen = curve_dialog(selection, config)
        _check_cancelled(cancel_path)
        loading = chosen[0] if chosen else None
        continuation = StandardCurveOptions(
            fit_method=selected_fit.method,
            back_calculate=back_calculate_samples,
            loading_protocol=loading.payload() if loading is not None else None,
        )
        return _success(
            command,
            WritebackPlan(
                status_message=f"XSTARS: {'BCA' if command is Command.BCA else 'Standard Curve'} 设置已确认"
            ),
            continuation=continuation.to_dict(),
        )
    elif command in _CURVE_COMMANDS and stage == "execute":
        raw_options = request.get("curveOptions")
        if not isinstance(raw_options, Mapping):
            raise ContractError(
                ErrorCode.INVALID_REQUEST, "curveOptions must be an object"
            )
        curve_options = StandardCurveOptions.from_dict(raw_options)
        config.preset_elisa_fit_method = curve_options.fit_method
        back_calculate_samples = curve_options.back_calculate
        loading = curve_options.loading()
    elif command in _CURVE_COMMANDS:
        if selection is None:
            raise WorkerCancelled("no data selection")
        curve_dialog = bca_dialog if command is Command.BCA else standard_dialog
        selected_fit, back_calculate_samples, *chosen = curve_dialog(selection, config)
        loading = chosen[0] if chosen else None
    elif command is Command.ELISA:
        if selection is None:
            raise WorkerCancelled("no data selection")
        config, selected_fit, show_fit_curve = elisa_dialog(selection, config)
    if selection is None:
        raise WorkerCancelled("no data selection")
    if selected_fit is not None and isinstance(
        getattr(selected_fit, "method", None), str
    ):
        config.preset_elisa_fit_method = selected_fit.method
    _check_cancelled(cancel_path)

    artifact_path = (job_directory / "chart.png").resolve()
    requested_export_path = config.export_path
    if command is Command.ELISA and requested_export_path:
        # This path came from the local Tk file chooser, not the HTTP request.
        config.export_path = requested_export_path
    else:
        config.export_path = str(artifact_path)
        config.export_format = "png"
    output_start = _output_start_cell(selection)
    convert_tables: list[TableWriteback] = []
    if (
        config.experiment_preset is ExperimentPreset.SUPERPLOT
        and getattr(config, "_convert_long_table", False)
        and command is not Command.QUICK
    ):
        from ..superplot import convert_long_table, looks_like_long_superplot

        if looks_like_long_superplot(selection.values, config):
            wide = convert_long_table(selection.values, config)
            row, column = parse_cell(output_start)
            convert_tables = [
                TableWriteback(start_cell=output_start, values=[["Wide Data"]]),
                TableWriteback(start_cell=cell_to_a1(row + 1, column), values=wide),
            ]
            output_start = cell_to_a1(row + 1 + len(wide) + 1, column)
    if command is Command.TRANSFORM_ONLY and transform_options.reshape is not None:
        reshaped = reshape_selection(
            selection, transform_options.reshape, output_start_cell=output_start
        )
        return _success(command, reshaped.writeback_plan)
    if command is Command.TRANSFORM_ONLY:
        config.export_path = ""
        transformed = transform_selection(
            selection,
            config,
            output_start_cell=output_start,
            include_stats=transform_options.include_stats,
        )
        transformed.writeback_plan.status_message += (
            "；高分辨率图片请使用 Ribbon 的 Export 按钮"
        )
        return _success(command, transformed.writeback_plan)
    if command is Command.BCA:
        if loading is None or not back_calculate_samples:
            raise ContractError(
                ErrorCode.INVALID_REQUEST, "BCA needs a loading protocol and the samples"
            )
    else:
        loading = None  # only the BCA tool makes a loading table
    if command in _CURVE_COMMANDS:
        config.export_path = ""
        sample = None
        if back_calculate_samples:
            sample_data = request.get("sampleSelection")
            if not isinstance(sample_data, Mapping):
                raise ContractError(
                    ErrorCode.INVALID_SELECTION,
                    "已启用样本反算，但未提供样本选区；请重试并选择样本区域",
                )
            sample = SelectionPayload.from_dict(sample_data)
        result = standard_curve_selection(
            selection,
            config,
            output_start_cell=output_start,
            fit_result=selected_fit,
            sample_payload=sample,
            loading=loading,
        )
        return _finalize_analysis(
            command, result, config, artifact_path, renderer="standard_curve"
        )
    if command is Command.ELISA:
        sample_data = request.get("sampleSelection")
        if not isinstance(sample_data, Mapping):
            raise ContractError(
                ErrorCode.INVALID_SELECTION, "sampleSelection must be an object"
            )
        sample = SelectionPayload.from_dict(sample_data)
        result = elisa_selections(
            selection,
            sample,
            config,
            output_start_cell=output_start,
            fit_result=selected_fit,
            show_fit_curve=show_fit_curve,
        )
    elif command is Command.SURVIVAL:
        result = analyze_survival_selection(
            selection,
            config,
            output_start_cell=output_start,
        )
    else:
        result = analyze_selection(
            selection,
            config,
            output_start_cell=output_start,
            include_processed_data=command in _PRESET_COMMANDS,
        )
        if convert_tables:
            result.writeback_plan.tables = convert_tables + list(result.writeback_plan.tables)
        if command is Command.QUICK:
            result.writeback_plan.status_message = quick_status(
                result.writeback_plan.status_message, quick_summary
            )
    if command in _DIALOG_COMMANDS or command is Command.ELISA:
        result.writeback_plan.status_message += (
            "；高分辨率图片请使用 Ribbon 的 Export 按钮"
        )
    _check_cancelled(cancel_path)
    renderer = "survival" if command is Command.SURVIVAL else "plot_engine"
    return _finalize_analysis(command, result, config, artifact_path, renderer=renderer)


def _error_result(code: ErrorCode, message: str) -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "ok": False,
        "status": "cancelled" if code is ErrorCode.CANCELLED else "error",
        "error": {"version": SCHEMA_VERSION, "code": code.value, "message": message},
    }


def run_worker(
    request_path: str | Path,
    result_path: str | Path,
    *,
    executor: Callable[[Mapping[str, Any], Path], dict[str, Any]] = execute_request,
) -> int:
    """Run one job, always attempting to atomically publish a result file."""
    try:
        request_file, result_file = _controlled_paths(
            Path(request_path), Path(result_path)
        )
    except Exception:
        return 2

    artifact_path = request_file.parent / "chart.png"
    try:
        request = _read_request(request_file)
        output = executor(request, request_file.parent)
        exit_code = 0
    except WorkerCancelled as exc:
        artifact_path.unlink(missing_ok=True)
        output = _error_result(ErrorCode.CANCELLED, str(exc))
        exit_code = 0
    except ContractError as exc:
        log_error("WPS", str(exc))
        artifact_path.unlink(missing_ok=True)
        output = _error_result(exc.code, str(exc))
        exit_code = 1
    except (KeyError, TypeError, ValueError) as exc:
        log_error("WPS", str(exc))
        artifact_path.unlink(missing_ok=True)
        output = _error_result(ErrorCode.ANALYSIS_FAILED, str(exc))
        exit_code = 1
    except Exception as exc:
        log_error("WPS", f"{type(exc).__name__}: {exc}")
        artifact_path.unlink(missing_ok=True)
        output = _error_result(ErrorCode.INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
        exit_code = 1

    try:
        atomic_write_json(result_file, output)
    except OSError:
        return 2
    return exit_code
