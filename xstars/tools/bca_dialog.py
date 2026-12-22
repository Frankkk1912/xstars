"""Tk window of the BCA tool (from 1.8): check the curve, confirm the protocol.

The BCA tool is its own ribbon button. It fits the BSA standards, then (after
the sample selection) writes the back-calculated concentrations and the
loading table. This window only confirms the protocol: a list of the
protocols on this computer and what the chosen one does. Its settings open
with Edit…; importing and exporting is in the Protocols window.
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox
from typing import Any

import numpy as np

try:
    import ttkbootstrap as ttkb

    HAS_TTKB = True
except ImportError:
    HAS_TTKB = False

from .. import protocol_file
from .protein_loading import LoadingProtocol
from .protocol_dialog import FIT_LABELS, EditProtocolDialog
from .protocols_dialog import ProtocolsDialog
from .standard_curve import CurveFitResult, fit_standard_curve

TITLE = "BCA Protein Loading"
MANAGE = "Manage protocols…"  # the list's last item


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
        self._chosen = ""  # the chosen protocol's name
        self._changed: Any = None  # its settings as edited for this run

    def show(self) -> BCAConfig | None:
        if HAS_TTKB:
            self._root = ttkb.Window(title=TITLE, themename="cosmo")
        else:
            self._root = tk.Tk()
            self._root.title(TITLE)
        self._build_ui()
        self._root.resizable(False, False)
        self._root.grab_set()
        self._root.mainloop()
        return self.result

    # -- layout ----------------------------------------------------------------

    def _build_ui(self) -> None:
        from tkinter import ttk

        root = self._root
        root.protocol("WM_DELETE_WINDOW", self._on_cancel)
        body = ttk.Frame(root, padding=(14, 12, 14, 0))
        body.pack(fill="both", expand=True)

        # Standards and their curve
        standards = ttk.Labelframe(body, text="BSA standards", padding=8)
        standards.pack(fill="x")
        self._plot = tk.Canvas(
            standards, width=110, height=70, highlightthickness=0, background="white")
        self._plot.pack(side="left", padx=(0, 12))
        text = ttk.Frame(standards)
        text.pack(side="left", fill="both", expand=True)
        levels = len(np.unique(self.conc))
        wells = sorted({int(n) for n in self.group_sizes.values()}) or [0]
        well_text = f"{wells[0]}" if len(wells) == 1 else f"{wells[0]}–{wells[-1]}"
        self._standards_text = f"{levels} concentrations, {well_text} well(s) each"
        self._standards = ttk.Label(text, text=self._standards_text)
        self._standards.pack(anchor="w")
        self._curve = ttk.Label(text, text="", wraplength=380)
        self._curve.pack(anchor="w", pady=(4, 0))

        # Protocol: choose one, see what it does
        protocol = ttk.Labelframe(body, text="Protocol", padding=8)
        protocol.pack(fill="x", pady=(10, 0))
        row = ttk.Frame(protocol)
        row.pack(fill="x")
        self._protocol_var = tk.StringVar()
        self._protocol_combo = ttk.Combobox(
            row, textvariable=self._protocol_var, state="readonly", width=50,
        )
        self._protocol_combo.pack(side="left", fill="x", expand=True)
        self._protocol_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_protocol())
        ttk.Button(row, text="Edit…", command=self._on_edit).pack(side="left", padx=(8, 0))
        self._summary = ttk.Label(protocol, text="", justify="left", wraplength=500)
        self._summary.pack(anchor="w", pady=(8, 0))
        self._status = ttk.Label(protocol, text="", wraplength=500, foreground="gray")
        self._status.pack(anchor="w", pady=(6, 0))

        ttk.Label(
            body, justify="left", wraplength=520, foreground="gray",
            text=(
                "Next: select the sample OD table, one column per sample, "
                "one row per well, sample names in the first row."
            ),
        ).pack(anchor="w", pady=(10, 0))

        bottom = ttk.Frame(root, padding=(14, 10, 14, 12))
        bottom.pack(fill="x")
        ttk.Button(bottom, text="OK, select samples…", command=self._on_ok).pack(
            side="right", padx=(6, 0))
        ttk.Button(bottom, text="Cancel", command=self._on_cancel).pack(side="right")

        self._load_protocols(protocol_file.last()[0])

    # -- protocols -------------------------------------------------------------

    def _load_protocols(self, chosen: str = "") -> None:
        """Read the protocols again and choose *chosen*, else keep the choice."""
        before = self._protocols.get(self._chosen)
        self._protocols = {p.name: p for p in protocol_file.available()}
        if chosen not in self._protocols:
            chosen = self._chosen if self._chosen in self._protocols else next(iter(self._protocols))
        now = self._protocols[chosen]
        # Edits belong to the protocol they were made on.
        if chosen != self._chosen or before is None or before.code() != now.code():
            self._changed = None
        self._chosen = chosen
        self._protocol_combo.configure(values=[*self._protocols, MANAGE])
        self._refresh()

    def current(self) -> Any:
        """The protocol the table will use: the chosen one, or its edited settings."""
        return self._changed or self._protocols[self._chosen]

    def _refresh(self) -> None:
        protocol = self.current()
        self._protocol_var.set(protocol.name)
        self._summary.configure(text="\n".join(protocol.settings.summary()))
        source = [protocol.author, protocol.code()]
        if self._changed is not None:
            source.insert(0, "Changed for this run, not saved")
        self._status.configure(text=" · ".join(part for part in source if part))
        if protocol.settings.fit_method != self._fitted_method:
            self._fit(protocol.settings.fit_method)

    def _on_protocol(self) -> None:
        name = self._protocol_var.get()
        if name == MANAGE:
            self._protocol_var.set(self.current().name)
            self._on_manage()
            return
        self._chosen = name
        self._changed = None
        self._refresh()

    def _on_manage(self) -> None:
        self._manager = ProtocolsDialog(
            self._root, chosen=self._chosen, on_close=self._load_protocols)

    def _on_edit(self) -> None:
        self._editor = EditProtocolDialog(
            self._root, self._protocols[self._chosen], settings=self.current().settings,
            on_use=self._use_settings, on_save=self._keep,
        )

    def _use_settings(self, settings: LoadingProtocol) -> None:
        """Use edited settings for this run, under the protocol's name + (changed)."""
        chosen = self._protocols[self._chosen]
        self._changed = None
        if settings.to_settings() != chosen.settings.to_settings():
            suffix = " (changed)"
            self._changed = protocol_file.ProtocolFile(
                "bca-loading", chosen.name[: 80 - len(suffix)] + suffix, settings,
                author=chosen.author, license=chosen.license,
                description="Settings changed in the BCA window",
            )
        self._refresh()

    def _keep(self, protocol: Any) -> None:
        try:
            protocol_file.keep(protocol)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Protocol", f"Could not save the protocol: {exc}",
                                 parent=self._root)
            return
        self._changed = None
        self._load_protocols(protocol.name)

    # -- curve -----------------------------------------------------------------

    def _fit(self, method: str) -> None:
        self._fitted_method = method
        try:
            self._fit_result = fit_standard_curve(self.conc, self.od, method=method)
        except ValueError as exc:
            self._fit_result = None
            self._curve.configure(text=f"Fitting failed: {exc}", foreground="red")
            self._draw()
            return
        fit = self._fit_result
        text = f"Curve: {FIT_LABELS.get(fit.method, fit.method)}"
        if fit.r_squared is not None:
            text += f", R² = {fit.r_squared:.4f}"
        self._curve.configure(text=text, foreground="")
        self._draw()

    def _draw(self) -> None:
        """The standards and their curve, small: enough to see a bad well."""
        plot, width, height, edge = self._plot, 110, 70, 6
        plot.delete("all")
        low, high = float(self.conc.min()), float(self.conc.max())
        grid = np.linspace(low, high, 60)
        line = np.array([])
        if self._fit_result is not None:
            with np.errstate(all="ignore"):
                line = np.asarray(self._fit_result.predict(grid), dtype=float)
        seen = np.concatenate([self.od, line[np.isfinite(line)]])
        bottom, top = float(seen.min()), float(seen.max())

        def spot(conc: float, od: float) -> tuple[float, float]:
            across = (conc - low) / ((high - low) or 1.0)
            up = (od - bottom) / ((top - bottom) or 1.0)
            return (edge + across * (width - 2 * edge), height - edge - up * (height - 2 * edge))

        points = [spot(c, o) for c, o in zip(grid, line) if np.isfinite(o)]
        if len(points) > 1:
            plot.create_line(*[value for point in points for value in point],
                             fill="#2780e3", width=2)
        for conc, od in zip(self.conc, self.od):
            x, y = spot(float(conc), float(od))
            plot.create_oval(x - 2, y - 2, x + 2, y + 2, fill="#444444", outline="")

    # -- buttons ---------------------------------------------------------------

    def _on_ok(self) -> None:
        if self._fit_result is None:
            messagebox.showerror(TITLE, "The standard curve could not be fitted.",
                                 parent=self._root)
            return
        protocol_file.remember(self._chosen, True)
        self.result = BCAConfig(self._fit_result, self.current())
        self._root.destroy()

    def _on_cancel(self) -> None:
        self.result = None
        self._root.destroy()
