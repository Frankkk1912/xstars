"""Tk window of the BCA tool (from 1.8): standards, protocol and loading settings.

The BCA tool is its own ribbon button. It fits the BSA standards, then (after
the sample selection) writes the back-calculated concentrations and the
loading table. This window picks the protocol, shows and edits its settings,
and imports, exports or keeps protocols.
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass, replace
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import numpy as np

try:
    import ttkbootstrap as ttkb

    HAS_TTKB = True
except ImportError:
    HAS_TTKB = False

from .. import protocol_file
from .protein_loading import LoadingProtocol
from .protocol_dialog import ProtocolForm, SaveProtocolDialog
from .standard_curve import CurveFitResult, fit_standard_curve

TITLE = "BCA Protein Loading"


@dataclass
class BCAConfig:
    """What the BCA window returns."""

    fit_result: CurveFitResult
    loading: Any  # protocol_file.ProtocolFile


class BCADialog:
    """Returns a :class:`BCAConfig`, or None when cancelled."""

    def __init__(
        self,
        conc: np.ndarray,
        od: np.ndarray,
        group_names: list[str],
        group_sizes: dict[str, int],
    ) -> None:
        self.conc = np.asarray(conc, dtype=float)
        self.od = np.asarray(od, dtype=float)
        self.group_names = group_names
        self.group_sizes = group_sizes
        self.result: BCAConfig | None = None
        self._fit_result: CurveFitResult | None = None
        self._fitted_method = ""
        self._protocols: dict[str, Any] = {}

    def show(self) -> BCAConfig | None:
        if HAS_TTKB:
            self._root = ttkb.Window(title=TITLE, themename="cosmo")
        else:
            self._root = tk.Tk()
            self._root.title(TITLE)
        self._build_ui()
        self._root.update_idletasks()
        self._root.minsize(
            self._root.winfo_reqwidth(),
            min(self._root.winfo_reqheight(), self._root.winfo_screenheight() - 80),
        )
        self._root.grab_set()
        self._root.mainloop()
        return self.result

    # -- layout ----------------------------------------------------------------

    def _build_ui(self) -> None:
        from tkinter import ttk

        root = self._root
        body = ttk.Frame(root, padding=(10, 10, 10, 0))
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # Standards
        standards = ttk.Labelframe(left, text="BSA standards", padding=8)
        standards.pack(fill="x")
        levels = len(np.unique(self.conc))
        wells = sorted({int(n) for n in self.group_sizes.values()}) or [0]
        well_text = f"{wells[0]}" if len(wells) == 1 else f"{wells[0]}–{wells[-1]}"
        ttk.Label(
            standards, justify="left", wraplength=320,
            text=(
                f"{levels} concentrations, {well_text} well(s) each\n"
                f"Concentration: {self.conc.min():.4g} – {self.conc.max():.4g}\n"
                f"OD: {self.od.min():.4g} – {self.od.max():.4g}"
            ),
        ).pack(anchor="w")

        # Curve
        curve = ttk.Labelframe(left, text="Standard curve", padding=6)
        curve.pack(fill="both", expand=True, pady=(8, 0))
        self._result_text = tk.Text(curve, height=10, width=40, state="disabled")
        self._result_text.pack(fill="both", expand=True)

        ttk.Label(
            left, justify="left", wraplength=320, foreground="gray",
            text=(
                "After OK, select the sample OD table: one column per sample, "
                "one row per well, sample names in the first row."
            ),
        ).pack(anchor="w", pady=(8, 0))

        # Protocol
        protocol = ttk.Labelframe(right, text="Protocol", padding=8)
        protocol.pack(fill="x")
        self._protocol_var = tk.StringVar()
        self._protocol_combo = ttk.Combobox(
            protocol, textvariable=self._protocol_var, state="readonly", width=44,
        )
        self._protocol_combo.pack(fill="x")
        self._protocol_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_protocol())
        buttons = ttk.Frame(protocol)
        buttons.pack(fill="x", pady=(6, 0))
        for label, command in (
            ("Import…", self._on_import), ("Export…", self._on_export),
            ("Save as…", self._on_save_as),
        ):
            ttk.Button(buttons, text=label, command=command).pack(side="left", padx=(0, 6))
        self._status = ttk.Label(protocol, text="", wraplength=420, foreground="gray")
        self._status.pack(anchor="w", pady=(6, 0))

        # Settings
        settings = ttk.Labelframe(right, text="Settings", padding=8)
        settings.pack(fill="both", expand=True, pady=(8, 0))
        # The settings scroll when the screen is too short for all of them.
        self._canvas = tk.Canvas(settings, highlightthickness=0, borderwidth=0)
        scroll = ttk.Scrollbar(settings, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=scroll.set)
        self._canvas.pack(side="left", fill="both", expand=True)
        self._scroll = scroll
        self._form = ProtocolForm(self._canvas, LoadingProtocol(), on_change=self._on_settings)
        self._canvas.create_window(0, 0, window=self._form.frame, anchor="nw")
        self._form.frame.bind("<Configure>", lambda _e: self._fit_settings())

        # OK / Cancel
        bottom = ttk.Frame(root, padding=10)
        bottom.pack(fill="x")
        ttk.Button(bottom, text="OK", command=self._on_ok).pack(side="right", padx=4)
        ttk.Button(bottom, text="Cancel", command=self._on_cancel).pack(side="right", padx=4)

        last_name, _on = protocol_file.last()
        self._load_protocols(last_name)
        self._fit_settings()

    def _fit_settings(self) -> None:
        """Show all settings, or as many as the screen allows with a scrollbar."""
        form = self._form.frame
        form.update_idletasks()
        width, height = form.winfo_reqwidth(), form.winfo_reqheight()
        root = self._root
        others = root.winfo_reqheight() - int(self._canvas.cget("height") or 0)
        room = root.winfo_screenheight() - 120 - max(others, 0)
        shown = max(min(height, room), 160)
        self._canvas.configure(width=width, height=shown, scrollregion=(0, 0, width, height))
        if shown < height:
            self._scroll.pack(side="right", fill="y")
        else:
            self._scroll.pack_forget()

    # -- protocols -------------------------------------------------------------

    def _load_protocols(self, chosen: str = "") -> None:
        self._protocols = {p.name: p for p in protocol_file.available()}
        names = list(self._protocols)
        self._protocol_combo.configure(values=names)
        if chosen not in self._protocols:
            chosen = self._protocol_var.get()
        if chosen not in self._protocols:
            chosen = names[0]
        self._protocol_var.set(chosen)
        self._on_protocol()

    def _selected(self) -> Any:
        return self._protocols[self._protocol_var.get()]

    def _on_protocol(self) -> None:
        settings, _unknown = LoadingProtocol.from_settings(self._selected().settings.to_settings())
        self._form.set_settings(settings)

    def current(self) -> Any:
        """The protocol the table will use: the chosen one, or the edited settings.

        ``ValueError`` when a field is not valid.
        """
        settings = self._form.read_settings()
        chosen = self._selected()
        if settings.to_settings() == chosen.settings.to_settings():
            return chosen
        suffix = " (changed)"
        return protocol_file.ProtocolFile(
            "bca-loading", chosen.name[: 80 - len(suffix)] + suffix, settings,
            author=chosen.author, license=chosen.license,
            description="Settings changed in the BCA window",
        )

    def _on_settings(self) -> None:
        try:
            protocol = self.current()
        except ValueError as exc:
            self._status.configure(text=str(exc), foreground="red")
            return
        changed = protocol is not self._selected()
        self._status.configure(
            foreground="gray",
            text=(
                ("Changed, not saved. " if changed else "")
                + f"{protocol.settings.describe()}  [{protocol.code()}]"
            ),
        )
        if protocol.settings.fit_method != self._fitted_method:
            self._fit(protocol.settings.fit_method)

    def _keep(self, protocol: Any) -> None:
        try:
            protocol_file.keep(protocol)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Protocol", f"Could not save the protocol: {exc}",
                                 parent=self._root)
            return
        self._load_protocols(protocol.name)

    def _on_save_as(self) -> None:
        try:
            settings = self._form.read_settings()
        except ValueError as exc:
            messagebox.showerror("Save protocol", str(exc), parent=self._root)
            return
        chosen = self._selected()
        builtin = chosen.author == "XSTARS" and chosen.name == protocol_file.BUILTIN_NAME
        SaveProtocolDialog(
            self._root, settings,
            name="My lab's BCA protocol" if builtin else chosen.name,
            author="" if builtin else chosen.author,
            description="" if builtin else chosen.description,
            license=chosen.license,
            on_save=self._keep,
        )

    def _on_import(self) -> None:
        path = filedialog.askopenfilename(
            parent=self._root, title="Import a loading protocol",
            filetypes=[("XSTARS protocol", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            protocol = protocol_file.read(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Import protocol", str(exc), parent=self._root)
            return
        if protocol.kind != "bca-loading":
            messagebox.showerror("Import protocol", "This is not a loading protocol.",
                                 parent=self._root)
            return
        lines = [
            protocol.name,
            f"by {protocol.author}" if protocol.author else "",
            protocol.description,
            "",
            protocol.settings.describe(),
            f"Code: {protocol.code()}",
        ]
        if protocol.skipped:
            lines.append("Skipped (made by a newer XSTARS): " + ", ".join(protocol.skipped))
        if protocol.name in self._protocols:
            lines.append(f"\nThis replaces your protocol called '{protocol.name}'.")
        if messagebox.askyesno(
            "Import protocol", "\n".join(lines) + "\n\nAdd it to your protocols?",
            parent=self._root,
        ):
            self._keep(replace(protocol, skipped=[]))

    def _on_export(self) -> None:
        try:
            protocol = self.current()
        except ValueError as exc:
            messagebox.showerror("Export protocol", str(exc), parent=self._root)
            return
        path = filedialog.asksaveasfilename(
            parent=self._root, title="Export the loading protocol",
            initialfile=protocol_file.file_name(protocol.name),
            defaultextension=".json",
            filetypes=[("XSTARS protocol", "*.json")],
        )
        if not path:
            return
        try:
            protocol_file.write(protocol, Path(path))
        except (OSError, ValueError) as exc:
            messagebox.showerror("Export protocol", str(exc), parent=self._root)

    # -- curve -----------------------------------------------------------------

    def _fit(self, method: str) -> None:
        self._fitted_method = method
        try:
            self._fit_result = fit_standard_curve(self.conc, self.od, method=method)
        except ValueError as exc:
            self._fit_result = None
            self._show(f"Fitting failed: {exc}")
            return
        fit = self._fit_result
        lines = [f"Method: {fit.method}", f"Equation: {fit.equation_str}"]
        if fit.r_squared is not None:
            lines.append(f"R² = {fit.r_squared:.6f}")
        for key, value in fit.params.items():
            lines.append(f"  {key} = {value}" if key == "n_points" else f"  {key} = {value:.6g}")
        self._show("\n".join(lines))

    def _show(self, text: str) -> None:
        self._result_text.configure(state="normal")
        self._result_text.delete("1.0", "end")
        self._result_text.insert("1.0", text)
        self._result_text.configure(state="disabled")

    # -- buttons ---------------------------------------------------------------

    def _on_ok(self) -> None:
        try:
            protocol = self.current()
        except ValueError as exc:
            messagebox.showerror(TITLE, str(exc), parent=self._root)
            return
        if self._fit_result is None:
            messagebox.showerror(TITLE, "The standard curve could not be fitted.",
                                 parent=self._root)
            return
        protocol_file.remember(self._protocol_var.get(), True)
        self.result = BCAConfig(self._fit_result, protocol)
        self._root.destroy()

    def _on_cancel(self) -> None:
        self.result = None
        self._root.destroy()
