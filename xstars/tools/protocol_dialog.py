"""Tk window to edit a protein loading protocol (from 1.8)."""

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
_FIELDS: list[tuple[str, str, object]] = [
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
_FOR_TARGET = {
    "final_concentration": "concentration", "total_volume": "concentration",
    "mass_per_lane": "mass", "lane_volume": "mass", "lanes": "mass",
}


class ProtocolDialog:
    """Edit a protocol; *on_save* gets the new ``ProtocolFile``."""

    def __init__(
        self, parent: tk.Misc, protocol: ProtocolFile,
        on_save: Callable[[ProtocolFile], None],
    ) -> None:
        self.protocol = protocol
        self.on_save = on_save
        self.window = tk.Toplevel(parent)
        self.window.title("Loading protocol")
        self.window.transient(parent.winfo_toplevel())
        self._vars: dict[str, tk.Variable] = {}
        self._widgets: dict[str, ttk.Widget] = {}
        self._build()
        self.window.grab_set()

    def _build(self) -> None:
        frame = ttk.Frame(self.window, padding=10)
        frame.pack(fill="both", expand=True)
        settings = self.protocol.settings
        row = 0
        for name, label, initial in (
            ("name", "Name", self.protocol.name),
            ("author", "Author", self.protocol.author),
            ("description", "Description", self.protocol.description),
        ):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=initial)
            entry = ttk.Entry(frame, textvariable=var, width=40)
            entry.grid(row=row, column=1, sticky="we", pady=2)
            self._vars[name] = var
            self._widgets[name] = entry
            row += 1
        ttk.Separator(frame).grid(row=row, column=0, columnspan=2, sticky="we", pady=6)
        row += 1
        for name, label, kind in _FIELDS:
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=2)
            value = getattr(settings, name)
            if isinstance(kind, dict):
                var = tk.StringVar(value=kind[value])
                widget = ttk.Combobox(
                    frame, textvariable=var, values=list(kind.values()),
                    state="readonly", width=38,
                )
                widget.bind("<<ComboboxSelected>>", lambda _e: self._sync())
            else:
                text = f"{value:g}" if isinstance(value, float) else str(value)
                var = tk.StringVar(value=text)
                widget = ttk.Entry(frame, textvariable=var, width=40)
            widget.grid(row=row, column=1, sticky="we", pady=2)
            self._vars[name] = var
            self._widgets[name] = widget
            row += 1
        self._lowest_var = tk.BooleanVar(value=settings.match_lowest)
        ttk.Checkbutton(
            frame, variable=self._lowest_var,
            text="Bring every sample to the highest the most dilute one allows",
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(6, 2))
        row += 1
        buttons = ttk.Frame(frame)
        buttons.grid(row=row, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=self.window.destroy).pack(side="right", padx=4)
        ttk.Button(buttons, text="Save", command=self._on_save).pack(side="right", padx=4)
        frame.columnconfigure(1, weight=1)
        self._sync()

    def _choice(self, name: str) -> str:
        kind = dict((field, kind) for field, _label, kind in _FIELDS)[name]
        shown = self._vars[name].get()
        assert isinstance(kind, dict)
        return next(key for key, label in kind.items() if label == shown)

    def _sync(self) -> None:
        target = self._choice("target")
        for name, needed in _FOR_TARGET.items():
            self._widgets[name].configure(state="normal" if target == needed else "disabled")

    def read(self) -> ProtocolFile:
        """The protocol as filled in; ``ValueError`` names what is wrong."""
        values: dict[str, object] = {}
        for name, label, kind in _FIELDS:
            if isinstance(kind, dict):
                values[name] = self._choice(name)
                continue
            text = self._vars[name].get().strip()
            if kind == "text":
                values[name] = text
                continue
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
        settings.check()
        name = self._vars["name"].get().strip()
        if not name:
            raise ValueError("Give the protocol a name.")
        return ProtocolFile(
            "bca-loading", name[:80], settings,
            author=self._vars["author"].get().strip()[:80],
            description=self._vars["description"].get().strip()[:1000],
            license=self.protocol.license,
        )

    def _on_save(self) -> None:
        try:
            protocol = self.read()
        except ValueError as exc:
            messagebox.showerror("Loading protocol", str(exc), parent=self.window)
            return
        self.on_save(protocol)
        self.window.destroy()
