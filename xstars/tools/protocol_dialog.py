"""Tk pieces for protein loading protocols (from 1.8).

``ProtocolForm`` shows a protocol's settings as fields inside a window (the
BCA tool's settings panel). ``SaveProtocolDialog`` asks for a name, author and
description to keep the current settings as a protocol.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable

from ..protocol_file import ProtocolFile
from .protein_loading import STANDARD_UNIT_LABELS, LoadingProtocol

FIT_LABELS = {
    "auto": "Auto",
    "four_pl": "4PL",
    "three_pl": "3PL (top=max)",
    "linear": "Linear",
    "log_linear_reg": "Log-linear",
    "interpolation": "Interpolation",
}
AVERAGE_LABELS = {
    "concentration": "Back-calculate each well, then average",
    "od": "Average the wells' OD, then back-calculate",
}
TARGET_LABELS = {
    "concentration": "Same concentration (µg/µL) in a set volume",
    "mass": "Same protein (µg) per lane",
}

# (field, label, kind); kind: "number", "int", "text", or a dict of choices
FIELDS: list[tuple[str, str, object]] = [
    ("standard_unit", "Standards in", STANDARD_UNIT_LABELS),
    ("fit_method", "Curve", FIT_LABELS),
    ("average", "Replicate wells", AVERAGE_LABELS),
    ("dilution_factor", "Samples diluted for the assay (×)", "number"),
    ("target", "Load", TARGET_LABELS),
    ("final_concentration", "Final concentration (µg/µL)", "number"),
    ("total_volume", "Volume per sample (µL)", "number"),
    ("mass_per_lane", "Protein per lane (µg)", "number"),
    ("lane_volume", "Volume per lane (µL)", "number"),
    ("lanes", "Lanes per sample", "int"),
    ("buffer_name", "Loading buffer", "text"),
    ("buffer_strength", "Loading buffer strength (×)", "number"),
    ("additive_name", "Additive (optional, e.g. DTT)", "text"),
    ("additive_strength", "Additive strength (×)", "number"),
    ("diluent_name", "Diluent", "text"),
    ("decimals", "Decimals of volumes", "int"),
]
_KINDS = {name: kind for name, _label, kind in FIELDS}
_FOR_TARGET = {
    "final_concentration": "concentration", "total_volume": "concentration",
    "mass_per_lane": "mass", "lane_volume": "mass", "lanes": "mass",
}


def _number_text(value: object) -> str:
    """A number as short text that reads back to exactly the same value."""
    if isinstance(value, float):
        short = f"{value:g}"
        return short if float(short) == value else repr(value)
    return str(value)


class ProtocolForm:
    """The settings of a loading protocol as fields in *parent*.

    *on_change* is called after any edit (with no arguments).
    """

    def __init__(
        self, parent: tk.Misc, settings: LoadingProtocol,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.frame = ttk.Frame(parent)
        self._on_change = None  # set after the first fill
        self._vars: dict[str, tk.Variable] = {}
        self.widgets: dict[str, ttk.Widget] = {}
        self._quiet = False
        for row, (name, label, kind) in enumerate(FIELDS):
            ttk.Label(self.frame, text=label).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar()
            if isinstance(kind, dict):
                widget = ttk.Combobox(
                    self.frame, textvariable=var, values=list(kind.values()),
                    state="readonly", width=38,
                )
            else:
                widget = ttk.Entry(self.frame, textvariable=var, width=40)
            widget.grid(row=row, column=1, sticky="we", pady=2, padx=(8, 0))
            var.trace_add("write", lambda *_args: self._changed())
            self._vars[name] = var
            self.widgets[name] = widget
        self._lowest_var = tk.BooleanVar()
        self._lowest_var.trace_add("write", lambda *_args: self._changed())
        ttk.Checkbutton(
            self.frame, variable=self._lowest_var,
            text="Bring every sample to the highest the most dilute one allows",
        ).grid(row=len(FIELDS), column=0, columnspan=2, sticky="w", pady=(6, 2))
        self.frame.columnconfigure(1, weight=1)
        self.set_settings(settings)
        self._on_change = on_change

    def set_settings(self, settings: LoadingProtocol) -> None:
        self._quiet = True
        try:
            for name, _label, kind in FIELDS:
                value = getattr(settings, name)
                if isinstance(kind, dict):
                    self._vars[name].set(kind[value])
                else:
                    self._vars[name].set(_number_text(value))
            self._lowest_var.set(bool(settings.match_lowest))
        finally:
            self._quiet = False
        self._changed()

    def _choice(self, name: str) -> str:
        kind = _KINDS[name]
        assert isinstance(kind, dict)
        shown = self._vars[name].get()
        return next((key for key, label in kind.items() if label == shown), next(iter(kind)))

    def _changed(self) -> None:
        if self._quiet:
            return
        target = self._choice("target")
        for name, needed in _FOR_TARGET.items():
            self.widgets[name].configure(state="normal" if target == needed else "disabled")
        if self._on_change is not None:
            self._on_change()

    def read_settings(self) -> LoadingProtocol:
        """The settings as filled in; ``ValueError`` names what is wrong."""
        values: dict[str, object] = {}
        for name, label, kind in FIELDS:
            if isinstance(kind, dict):
                values[name] = self._choice(name)
                continue
            raw = self._vars[name].get()
            if kind == "text":
                values[name] = raw  # as typed: it is part of the protocol
                continue
            text = raw.strip()
            try:
                number = float(text)
            except ValueError:
                raise ValueError(f"{label}: enter a number.") from None
            if kind == "int":
                if not number.is_integer():
                    raise ValueError(f"{label}: enter a whole number.")
                values[name] = int(number)
            else:
                values[name] = number
        values["match_lowest"] = bool(self._lowest_var.get())
        settings = LoadingProtocol(**values)  # type: ignore[arg-type]
        problems = settings.problems()
        if problems:
            raise ValueError("; ".join(problems).capitalize() + ".")
        return settings


class SaveProtocolDialog:
    """Name the current settings and keep them; *on_save* gets the protocol."""

    def __init__(
        self, parent: tk.Misc, settings: LoadingProtocol, *, name: str = "",
        author: str = "", description: str = "", license: str = "CC0-1.0",
        on_save: Callable[[ProtocolFile], None],
    ) -> None:
        self.settings = settings
        self.license = license
        self.on_save = on_save
        self.parent = parent
        self.window = tk.Toplevel(parent)
        self.window.protocol("WM_DELETE_WINDOW", self._close)
        self.window.title("Save protocol")
        self.window.transient(parent.winfo_toplevel())
        frame = ttk.Frame(self.window, padding=10)
        frame.pack(fill="both", expand=True)
        self._vars: dict[str, tk.StringVar] = {}
        for row, (key, label, initial) in enumerate((
            ("name", "Name", name),
            ("author", "Author (your lab)", author),
            ("description", "What it is for", description),
        )):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=initial)
            ttk.Entry(frame, textvariable=var, width=44).grid(
                row=row, column=1, sticky="we", pady=2, padx=(8, 0))
            self._vars[key] = var
        ttk.Label(
            frame, text=settings.describe(), wraplength=420, foreground="gray",
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        buttons = ttk.Frame(frame)
        buttons.grid(row=4, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=self._close).pack(side="right", padx=4)
        ttk.Button(buttons, text="Save", command=self._on_save).pack(side="right", padx=4)
        frame.columnconfigure(1, weight=1)
        self.window.grab_set()

    def _close(self) -> None:
        """Close and give the grab back, so the BCA window stays modal."""
        self.window.grab_release()
        self.window.destroy()
        try:
            self.parent.winfo_toplevel().grab_set()
        except tk.TclError:
            pass

    def read(self) -> ProtocolFile:
        name = self._vars["name"].get().strip()
        if not name:
            raise ValueError("Give the protocol a name.")
        return ProtocolFile(
            "bca-loading", name[:80], self.settings,
            author=self._vars["author"].get().strip()[:80],
            description=self._vars["description"].get().strip()[:1000],
            license=self.license,
        )

    def _on_save(self) -> None:
        try:
            protocol = self.read()
        except ValueError as exc:
            messagebox.showerror("Save protocol", str(exc), parent=self.window)
            return
        self._close()
        self.on_save(protocol)
