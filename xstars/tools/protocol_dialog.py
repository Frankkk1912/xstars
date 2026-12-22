"""Tk pieces for protein loading protocols (from 1.8).

``EditProtocolDialog`` opens from the Edit… buttons of the BCA and Protocols
windows and shows a protocol's settings as fields (``ProtocolForm``): use them
for this run (BCA), save them, or keep them as a new protocol. ``SaveProtocolDialog`` asks for its name, author
and description.
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import replace
from tkinter import messagebox, ttk
from typing import Callable

from .. import protocol_file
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
LOADING = "Loading"
SECTIONS = [
    ("Standards and samples", ["standard_unit", "fit_method", "dilution_factor", "average"]),
    (LOADING, ["target", *_FOR_TARGET]),
    ("Reagents", [
        "buffer_name", "buffer_strength", "additive_name", "additive_strength",
        "diluent_name", "decimals",
    ]),
]


def _number_text(value: object) -> str:
    """A number as short text that reads back to exactly the same value."""
    if isinstance(value, float):
        short = f"{value:g}"
        return short if float(short) == value else repr(value)
    return str(value)


class ProtocolForm:
    """The settings of a loading protocol as fields in *parent*, in sections.

    Only the fields of the chosen way to load are shown.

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
        self._starts: dict[str, int] = {}  # section -> its first row of fields
        self._quiet = False
        self.cells: dict[str, ttk.Frame] = {}
        kinds = {name: (label, kind) for name, label, kind in FIELDS}
        for column in (0, 1):
            self.frame.columnconfigure(column, weight=1, uniform="fields")
        row = 0
        for title, names in SECTIONS:
            ttk.Label(self.frame, text=title, font=("TkDefaultFont", 11, "bold")).grid(
                row=row, column=0, columnspan=2, sticky="w", pady=(8 if row else 0, 2))
            row += 1
            for name in names:
                label, kind = kinds[name]
                cell = ttk.Frame(self.frame)
                ttk.Label(cell, text=label).pack(anchor="w")
                var = tk.StringVar()
                if isinstance(kind, dict):
                    widget = ttk.Combobox(
                        cell, textvariable=var, values=list(kind.values()),
                        state="readonly", width=38,
                    )
                else:
                    widget = ttk.Entry(cell, textvariable=var, width=40)
                widget.pack(fill="x")
                var.trace_add("write", lambda *_args: self._changed())
                self._vars[name] = var
                self.widgets[name] = widget
                self.cells[name] = cell
            self._starts[title] = row
            row += (len(names) + 1) // 2
            if title == LOADING:
                self._lowest_var = tk.BooleanVar()
                self._lowest_var.trace_add("write", lambda *_args: self._changed())
                ttk.Checkbutton(
                    self.frame, variable=self._lowest_var,
                    text="Load every sample at what the most dilute one allows",
                ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(6, 0))
                row += 1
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
        for title, names in SECTIONS:
            shown = [name for name in names if _FOR_TARGET.get(name, target) == target]
            for name in set(names) - set(shown):
                self.cells[name].grid_remove()
            for place, name in enumerate(shown):
                self.cells[name].grid(
                    row=self._starts[title] + place // 2, column=place % 2,
                    sticky="we", pady=3, padx=(0, 8) if place % 2 == 0 else (8, 0),
                )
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


def center_on(window: tk.Toplevel, parent: tk.Misc) -> None:
    """Put *window* over *parent*, inside the screen."""
    window.update_idletasks()
    top = parent.winfo_toplevel()
    width, height = window.winfo_reqwidth(), window.winfo_reqheight()
    x = top.winfo_rootx() + (top.winfo_width() - width) // 2
    y = top.winfo_rooty() + (top.winfo_height() - height) // 3
    x = max(0, min(x, window.winfo_screenwidth() - width))
    y = max(0, min(y, window.winfo_screenheight() - height - 60))
    window.geometry(f"+{x}+{y}")


def close_modal(window: tk.Toplevel, parent: tk.Misc) -> None:
    """Close *window* and give the grab back, so the window under it stays modal."""
    window.grab_release()
    window.destroy()
    try:
        parent.winfo_toplevel().grab_set()
    except tk.TclError:
        pass


class EditProtocolDialog:
    """A protocol's settings as fields, over the window it was opened from.

    With *on_use* (the BCA window) they can be used for this run only. Without
    it (the Protocols window) a saved protocol can be changed in place; the
    built-in one only becomes a new protocol. *on_save* gets a protocol to
    keep. Cancel changes nothing.
    """

    def __init__(
        self, parent: tk.Misc, protocol: ProtocolFile, *,
        settings: LoadingProtocol | None = None,
        on_use: Callable[[LoadingProtocol], None] | None = None,
        on_save: Callable[[ProtocolFile], None],
    ) -> None:
        self.parent = parent
        self.protocol = protocol
        self._builtin = protocol.name == protocol_file.BUILTIN_NAME
        self.on_use = on_use
        self.on_save = on_save
        self.window = tk.Toplevel(parent)
        self.window.title("Edit protocol")
        self.window.transient(parent.winfo_toplevel())
        self.window.protocol("WM_DELETE_WINDOW", self._close)

        head = ttk.Frame(self.window, padding=(12, 10, 12, 0))
        head.pack(fill="x")
        ttk.Label(head, text=protocol.name, wraplength=600).pack(anchor="w")

        # Buttons and message first, so they stay in view on a short screen.
        bottom = ttk.Frame(self.window, padding=(12, 4, 12, 10))
        bottom.pack(side="bottom", fill="x")
        self._status = ttk.Label(bottom, text="", wraplength=600)
        self._status.pack(anchor="w", pady=(0, 6))
        actions: list[tuple[str, Callable[[], None]]] = [
            ("Save as new protocol…", self._on_save_as), ("Cancel", self._close)]
        if on_use is not None:
            self._hint = "Changes are used for this run only, unless you save them."
            actions.insert(0, ("Use for this run", self._on_use))
        elif self._builtin:
            self._hint = "The built-in protocol stays as it is. Save yours as a new one."
        else:
            self._hint = f"Save changes '{protocol.name}' on this computer."
            actions.insert(0, ("Save", self._on_save))
        self.buttons: dict[str, ttk.Button] = {}
        for label, command in actions:  # from the right
            button = ttk.Button(bottom, text=label, command=command)
            button.pack(side="right", padx=(6, 0))
            self.buttons[label] = button

        # The settings scroll when the screen is too short for all of them.
        middle = ttk.Frame(self.window, padding=(12, 8, 12, 4))
        middle.pack(fill="both", expand=True)
        self._canvas = tk.Canvas(middle, highlightthickness=0, borderwidth=0)
        self._scroll = ttk.Scrollbar(middle, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=self._scroll.set)
        self._canvas.pack(side="left", fill="both", expand=True)
        self.form = ProtocolForm(
            self._canvas, settings or protocol.settings, on_change=self._on_change)
        self._canvas.create_window(0, 0, window=self.form.frame, anchor="nw")
        self._on_change()
        self._fit_settings()
        self.window.resizable(False, False)
        center_on(self.window, parent)
        self.window.grab_set()

    def _fit_settings(self) -> None:
        """Show all settings, or as many as the screen allows with a scrollbar."""
        self.window.update_idletasks()
        form = self.form.frame
        width, height = form.winfo_reqwidth(), form.winfo_reqheight()
        others = self.window.winfo_reqheight() - self._canvas.winfo_reqheight()
        shown = max(min(height, self.window.winfo_screenheight() - 120 - others), 160)
        self._canvas.configure(width=width, height=shown, scrollregion=(0, 0, width, height))
        if shown < height:
            self._scroll.pack(side="right", fill="y")
        else:
            self._scroll.pack_forget()

    def _close(self) -> None:
        close_modal(self.window, self.parent)

    def _on_change(self) -> None:
        try:
            self.form.read_settings()
        except ValueError as exc:
            self._status.configure(text=str(exc), foreground="red")
        else:
            self._status.configure(text=self._hint, foreground="gray")

    def _read(self) -> LoadingProtocol | None:
        try:
            return self.form.read_settings()
        except ValueError as exc:
            messagebox.showerror("Edit protocol", str(exc), parent=self.window)
            return None

    def _on_use(self) -> None:
        settings = self._read()
        if settings is not None and self.on_use is not None:
            self._close()
            self.on_use(settings)

    def _on_save(self) -> None:
        """Change the protocol itself; its name, author and license stay."""
        settings = self._read()
        if settings is not None:
            self._saved(replace(self.protocol, settings=settings, created_with="", skipped=[]))

    def _on_save_as(self) -> None:
        settings = self._read()
        if settings is None:
            return
        base, builtin = self.protocol, self._builtin
        SaveProtocolDialog(
            self.window, settings,
            name="My lab's BCA protocol" if builtin else base.name,
            author="" if builtin else base.author,
            description="" if builtin else base.description,
            license=base.license,
            on_save=self._saved,
        )

    def _saved(self, protocol: ProtocolFile) -> None:
        self._close()
        self.on_save(protocol)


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
        self.window.resizable(False, False)
        center_on(self.window, parent)
        self.window.grab_set()

    def _close(self) -> None:
        close_modal(self.window, self.parent)

    def read(self) -> ProtocolFile:
        name = self._vars["name"].get().strip()
        if not name:
            raise ValueError("Give the protocol a name.")
        if name == protocol_file.BUILTIN_NAME:
            raise ValueError("That is the built-in protocol's name. Choose another one.")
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
        if protocol.name in {kept.name for kept in protocol_file.saved(protocol.kind)}:
            if not messagebox.askyesno(
                "Save protocol", f"Replace your protocol called '{protocol.name}'?",
                parent=self.window,
            ):
                return
        self._close()
        self.on_save(protocol)
