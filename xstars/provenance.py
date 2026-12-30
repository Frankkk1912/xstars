"""Where a figure came from, written into the files XSTARS saves.

Each figure XSTARS draws carries a small record: the XSTARS version and
analysis rules, the test that ran and whether the user chose it or Auto did,
and the data fingerprint (``xstars.fingerprint``) when the table is known.
``export_figure`` writes it into the file:

- PNG: text chunks ``xstars-data-sha256`` and ``xstars-provenance``, plus
  ``Description`` with both lines
- SVG: ``<dc:description>``
- PDF: ``/Subject`` (and ``/Keywords`` holds the fingerprint alone)
- TIFF and JPEG: ImageDescription (tag 270)

The text block always starts with ``xstars-data-sha256: <hex>`` when there is
a fingerprint, so readers that only search for that line (XLUMEN 0.5) work.
Format: ``docs/contract/figure-metadata.md``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import __version__
from .fingerprint import METADATA_KEY, RULE

PROVENANCE_KEY = "xstars-provenance"
_ATTRIBUTE = "_xstars_provenance"
# Where the table was selected (config fields and provenance keys alike).
SOURCE_KEYS = ("source_workbook", "source_sheet", "source_range")


def source_location(workbook: Any = "", sheet: Any = "", cell_range: Any = "") -> dict[str, str]:
    """The three source fields for a selection, as ``PrismConfig`` takes them.

    *workbook* is cut down to its file name: a folder path can hold a user
    name and must not travel with a figure. ``$`` signs are dropped from the
    range (``$A$1:$C$7`` becomes ``A1:C7``).
    """
    name = str(workbook or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    return {
        "source_workbook": name,
        "source_sheet": str(sheet or "").strip(),
        "source_range": str(cell_range or "").strip().replace("$", ""),
    }


_FILE_NAME_RE = re.compile(r".+\.[A-Za-z0-9]{2,5}")


def workbook_file_name(name: Any) -> str:
    """*name* when it is a file name such as ``data.xlsx``, else ``""``.

    For hosts that only give a workbook's display name (WPS): a workbook that
    was never saved is called "Book1" or "工作簿1", which names no file.
    """
    text = source_location(name)["source_workbook"]
    return text if _FILE_NAME_RE.fullmatch(text) else ""


def set_source_workbook(figure: Any, name: Any) -> None:
    """Give *figure*'s record the workbook file name it is exported from.

    The record was made when the chart was drawn; the workbook may have been
    saved or renamed since. An empty *name* changes nothing.
    """
    info = provenance_of(figure)
    name = source_location(name)["source_workbook"]
    if info is not None and name:
        info["source_workbook"] = name
        attach(figure, info)


def analysis_provenance(config: Any, stats_result: Any = None) -> dict[str, Any]:
    """The record for a figure drawn from *config* and *stats_result*."""
    info: dict[str, Any] = {
        "generator": f"XSTARS {__version__}",
        "xstars_version": __version__,
        "analysis_version": str(getattr(config, "analysis_version", "")),
    }
    preset = getattr(config, "experiment_preset", None)
    info["preset"] = getattr(preset, "value", "none")
    fp = str(getattr(config, "data_sha256", "") or "")
    if fp:
        info["data_sha256"] = fp
        info["fingerprint_rule"] = RULE
    where = source_location(*(getattr(config, key, "") for key in SOURCE_KEYS))
    info.update({key: value for key, value in where.items() if value})
    if stats_result is not None:
        selection = str(getattr(stats_result, "selection", "") or "")
        info["test"] = str(getattr(stats_result, "method", "") or "") or str(
            getattr(stats_result, "omnibus_test", "") or ""
        )
        info["test_choice"] = selection.lower() if selection else "auto"
        auto_method = str(getattr(stats_result, "auto_method", "") or "")
        if auto_method:
            info["auto_test"] = auto_method
        reason = str(getattr(stats_result, "auto_reason", "") or "")
        if reason:
            info["auto_reason"] = reason
        data_type = str(getattr(stats_result, "data_type", "") or "")
        if data_type:
            info["data_type"] = data_type
        survival_test = str(getattr(stats_result, "test", "") or "")
        is_survival = survival_test in {"logrank", "gehan_breslow_wilcoxon"}
        if not is_survival:
            info["paired"] = bool(getattr(config, "paired", False))
            if getattr(stats_result, "log_ratios", False):
                info["paired"] = True  # matched by row
                info["wb_matched"] = True
            control = getattr(stats_result, "control_group", None)
            info["comparisons"] = "vs_control" if control else "all_pairs"
            if control:
                info["control_group"] = str(control)
        info["alpha"] = float(getattr(config, "alpha", 0.05))
        grouped = getattr(stats_result, "grouped", None)
        if grouped is not None:
            # A grouped chart: clusters of series from a labeled table (1.8)
            info["layout"] = "grouped"
            info["grouped_stats"] = str(grouped.mode)
            info["cluster_factor"] = str(grouped.cluster_factor)
        if is_survival:
            info["preset"] = "survival"
            info["survival_test"] = survival_test
            info["test_choice"] = "auto" if survival_test == "logrank" else "user"
            table = getattr(stats_result, "table", None)
            if table is not None:
                info["censor_code"] = (
                    f"{table.event_code}=event,{table.censor_code}=censored"
                )
                unit = str(getattr(table, "time_unit", "") or "")
                if unit:
                    info["time_unit"] = unit
            unit = str(getattr(config, "survival_time_unit", "") or "")
            if unit:
                info["time_unit"] = unit
    table = getattr(config, "superplot_data", None)
    if table is not None:
        from .superplot import provenance_fields
        info.update(provenance_fields(table, config))
    return info


def curve_provenance(config: Any, fit_method: str) -> dict[str, Any]:
    """The record for a standard-curve figure."""
    info = analysis_provenance(config)
    info["figure"] = "standard_curve"
    info["fit"] = str(fit_method)
    return info


def attach(figure: Any, info: dict[str, Any]) -> Any:
    """Store *info* on *figure* for ``export_figure``; returns the figure."""
    if figure is not None:
        setattr(figure, _ATTRIBUTE, dict(info))
    return figure


def provenance_of(figure: Any) -> dict[str, Any] | None:
    info = getattr(figure, _ATTRIBUTE, None)
    return dict(info) if isinstance(info, dict) else None


def metadata_text(info: dict[str, Any]) -> str:
    """The text block written into files: fingerprint line first, ASCII only."""
    lines = []
    fp = info.get("data_sha256")
    if fp:
        lines.append(f"{METADATA_KEY}: {fp}")
    lines.append(f"{PROVENANCE_KEY}: {provenance_json(info)}")
    return "\n".join(lines)


def provenance_json(info: dict[str, Any]) -> str:
    return json.dumps(info, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def parse_metadata_text(text: str) -> dict[str, Any]:
    """Read a block written by ``metadata_text`` (for tests and XLUMEN)."""
    result: dict[str, Any] = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == METADATA_KEY:
            result["data_sha256"] = value.lower()
        elif key == PROVENANCE_KEY:
            try:
                result["provenance"] = json.loads(value)
            except ValueError:
                pass
    return result


def savefig_options(figure: Any, path: str) -> dict[str, Any]:
    """``savefig`` keyword arguments that write the figure's record into *path*."""
    info = provenance_of(figure)
    if info is None:
        return {}
    suffix = str(path).rsplit(".", 1)[-1].lower() if "." in str(path) else "png"
    text = metadata_text(info)
    fp = info.get("data_sha256", "")
    creator = f"XSTARS {info.get('xstars_version', __version__)}"
    if suffix == "png":
        meta = {"Software": creator, "Description": text, PROVENANCE_KEY: provenance_json(info)}
        if fp:
            meta[METADATA_KEY] = fp
        return {"metadata": meta}
    if suffix == "svg":
        return {"metadata": {"Description": text, "Creator": creator}}
    if suffix == "pdf":
        meta = {"Subject": text, "Creator": creator}
        if fp:
            meta["Keywords"] = f"{METADATA_KEY}={fp}"
        return {"metadata": meta}
    if suffix in ("tif", "tiff"):
        return {"pil_kwargs": {"description": text}}
    if suffix in ("jpg", "jpeg"):
        try:
            from PIL import Image

            exif = Image.Exif()
            exif[270] = text  # ImageDescription
            exif[305] = creator  # Software
            return {"pil_kwargs": {"exif": exif.tobytes()}}
        except Exception:  # noqa: BLE001 - metadata is best effort for JPEG
            return {}
    return {}
