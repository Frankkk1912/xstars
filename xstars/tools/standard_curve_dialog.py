"""Tkinter dialog for standard curve fitting settings."""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import numpy as np

try:
    import ttkbootstrap as ttkb
    from ttkbootstrap.constants import *
    HAS_TTKB = True
except ImportError:
    HAS_TTKB = False

from .. import protocol_file
from .standard_curve import CurveFitResult, fit_standard_curve


@dataclass
class StandardCurveConfig:
    """Configuration returned by the standard curve dialog."""
    fit_method: str = "auto"
    fit_result: CurveFitResult | None = None
    back_calculate: bool = True
    # From 1.8: a protein loading protocol (``protocol_file.ProtocolFile``)
    loading: Any = None


class StandardCurveDialog:
    """Dialog for standard curve fitting: pick method, preview fit, choose back-calc.

    Input is a wide DataFrame (columns = concentration labels, rows = OD replicates).
    The dialog extracts concentrations from column names and flattens OD values.
    """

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
        self.result: StandardCurveConfig | None = None
        self._fit_result: CurveFitResult | None = None
        self._protocols: dict[str, Any] = {}

    def show(self) -> StandardCurveConfig | None:
        if HAS_TTKB:
            self._root = ttkb.Window(
                title="Standard Curve Tool",
                themename="cosmo",
                resizable=(False, True),
                minsize=(520, 420),
            )
        else:
            self._root = tk.Tk()
            self._root.title("Standard Curve Tool")
            self._root.resizable(False, True)
            self._root.minsize(480, 400)
        self._build_ui()
        # The loading section makes the window taller: never shrink it below
        # what it needs, or the OK button is cut off.
        self._root.update_idletasks()
        self._root.minsize(self._root.winfo_reqwidth(), self._root.winfo_reqheight())
        self._root.grab_set()
        self._root.mainloop()
        return self.result

    def _build_ui(self) -> None:
        root = self._root
        pad = {"padx": 10, "pady": 5}

        if HAS_TTKB:
            ttk = ttkb
        else:
            from tkinter import ttk as ttk

        # --- Data summary ---
        summary_frame = ttk.Labelframe(root, text="Standard Data", padding=8)
        summary_frame.pack(fill="x", **pad)

        summary_text = "  |  ".join(
            f"{g}: n={self.group_sizes.get(g, 0)}" for g in self.group_names
        )
        n_unique = len(np.unique(self.conc))
        n_total = len(self.conc)
        conc_range = f"{self.conc.min():.4g} – {self.conc.max():.4g}"
        od_range = f"{self.od.min():.4g} – {self.od.max():.4g}"
        detail_text = (
            f"{summary_text}\n"
            f"{n_unique} concentration levels, {n_total} data points\n"
            f"Concentration range: {conc_range}\n"
            f"OD range: {od_range}"
        )
        ttk.Label(summary_frame, text=detail_text, wraplength=460).pack(anchor="w")

        # --- Fit method ---
        method_frame = ttk.Labelframe(root, text="Fitting Method", padding=6)
        method_frame.pack(fill="x", **pad)

        self._method_var = tk.StringVar(value="Auto")
        method_labels = {
            "Auto": "auto",
            "4PL": "four_pl",
            "3PL (top=max)": "three_pl",
            "Linear": "linear",
            "Log-linear": "log_linear_reg",
            "Interpolation": "interpolation",
        }
        self._method_map = method_labels
        combo = ttk.Combobox(
            method_frame,
            textvariable=self._method_var,
            values=list(method_labels.keys()),
            state="readonly",
            width=20,
        )
        combo.pack(side="left", padx=8, pady=4)

        if HAS_TTKB:
            fit_btn = ttkb.Button(
                method_frame, text="Fit", command=self._on_fit,
                bootstyle="primary", width=8,
            )
        else:
            fit_btn = ttk.Button(method_frame, text="Fit", command=self._on_fit)
        fit_btn.pack(side="left", padx=8)

        # --- Fit results ---
        result_frame = ttk.Labelframe(root, text="Fit Results", padding=6)
        result_frame.pack(fill="both", **pad)

        self._result_text = tk.Text(result_frame, height=6, width=55, state="disabled",
                                    font=("Consolas", 9) if HAS_TTKB else None)
        self._result_text.pack(fill="both", expand=True, padx=4, pady=4)


        # --- Back-calculate option ---
        opts_frame = ttk.Labelframe(root, text="Options", padding=6)
        opts_frame.pack(fill="x", **pad)

        self._back_calc_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            opts_frame,
            text="Back-calculate sample concentrations (select data next)",
            variable=self._back_calc_var,
            command=self._sync_loading,
        ).pack(anchor="w", padx=8)

        # --- Protein loading (BCA), from 1.8 ---
        loading_frame = ttk.Labelframe(root, text="Protein Loading (BCA)", padding=6)
        loading_frame.pack(fill="x", **pad)
        last_name, last_on = protocol_file.last()
        self._loading_var = tk.BooleanVar(value=last_on)
        self._loading_check = ttk.Checkbutton(
            loading_frame,
            text="Make a loading table: what to pipette for equal protein",
            variable=self._loading_var,
            command=self._sync_loading,
        )
        self._loading_check.pack(anchor="w", padx=8)
        row = ttk.Frame(loading_frame)
        row.pack(fill="x", padx=8, pady=(4, 0))
        ttk.Label(row, text="Protocol").pack(side="left")
        self._protocol_var = tk.StringVar()
        self._protocol_combo = ttk.Combobox(
            row, textvariable=self._protocol_var, state="readonly", width=34,
        )
        self._protocol_combo.pack(side="left", padx=(8, 0), fill="x", expand=True)
        self._protocol_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_protocol())
        buttons = ttk.Frame(loading_frame)
        buttons.pack(fill="x", padx=8, pady=(4, 0))
        self._protocol_buttons = [
            ttk.Button(buttons, text=label, command=command)
            for label, command in (
                ("Edit…", self._on_edit), ("Import…", self._on_import),
                ("Export…", self._on_export),
            )
        ]
        for button in self._protocol_buttons:
            button.pack(side="left", padx=(0, 6))
        self._protocol_text = ttk.Label(loading_frame, text="", wraplength=460,
                                        foreground="gray")
        self._protocol_text.pack(anchor="w", padx=8, pady=(4, 0))
        self._load_protocols(last_name)

        # --- OK / Cancel ---
        btn_frame = ttk.Frame(root)
        btn_frame.pack(fill="x", padx=10, pady=(5, 10))
        if HAS_TTKB:
            ttkb.Button(
                btn_frame, text="OK", command=self._on_ok,
                bootstyle="success", width=10,
            ).pack(side="right", padx=4)
            ttkb.Button(
                btn_frame, text="Cancel", command=self._on_cancel,
                bootstyle="secondary", width=10,
            ).pack(side="right", padx=4)
        else:
            ttk.Button(btn_frame, text="OK", command=self._on_ok).pack(
                side="right", padx=4
            )
            ttk.Button(btn_frame, text="Cancel", command=self._on_cancel).pack(
                side="right", padx=4
            )

        # Auto-fit on open
        self._on_fit()

    def _on_fit(self) -> None:
        method_label = self._method_var.get()
        method = self._method_map.get(method_label, "auto")

        try:
            self._fit_result = fit_standard_curve(self.conc, self.od, method=method)
        except ValueError as e:
            self._show_result_text(f"Fitting failed: {e}")
            self._fit_result = None
            return

        fr = self._fit_result
        lines = [
            f"Method: {fr.method}",
            f"Equation: {fr.equation_str}",
        ]
        if fr.r_squared is not None:
            lines.append(f"R² = {fr.r_squared:.6f}")
        for k, v in fr.params.items():
            if k != "n_points":
                lines.append(f"  {k} = {v:.6g}")
            else:
                lines.append(f"  {k} = {v}")
        self._show_result_text("\n".join(lines))

    def _show_result_text(self, text: str) -> None:
        self._result_text.configure(state="normal")
        self._result_text.delete("1.0", "end")
        self._result_text.insert("1.0", text)
        self._result_text.configure(state="disabled")

    # -- protein loading -----------------------------------------------------

    def _load_protocols(self, chosen: str = "") -> None:
        self._protocols = {p.name: p for p in protocol_file.available()}
        names = list(self._protocols)
        self._protocol_combo.configure(values=names)
        if chosen not in self._protocols:
            chosen = self._protocol_var.get()
        if chosen not in self._protocols:
            chosen = names[0]
        self._protocol_var.set(chosen)
        self._on_protocol(refit=False)

    def _protocol(self) -> Any:
        return self._protocols.get(self._protocol_var.get())

    def _on_protocol(self, refit: bool = True) -> None:
        protocol = self._protocol()
        if protocol is None:
            return
        self._protocol_text.configure(
            text=f"{protocol.settings.describe()}  [{protocol.code()}]"
        )
        method = protocol.settings.fit_method
        label = next((k for k, v in self._method_map.items() if v == method), None)
        if refit and self._loading_var.get() and method != "auto" and label:
            self._method_var.set(label)
            self._on_fit()
        self._sync_loading()

    def _sync_loading(self) -> None:
        back = self._back_calc_var.get()
        self._loading_check.configure(state="normal" if back else "disabled")
        on = back and self._loading_var.get()
        self._protocol_combo.configure(state="readonly" if on else "disabled")
        for button in self._protocol_buttons:
            button.configure(state="normal" if on else "disabled")

    def _keep(self, protocol: Any) -> None:
        try:
            protocol_file.keep(protocol)
        except OSError as exc:
            messagebox.showerror("Protocol", f"Could not save the protocol: {exc}",
                                 parent=self._root)
            return
        self._load_protocols(protocol.name)

    def _on_edit(self) -> None:
        from .protocol_dialog import ProtocolDialog

        protocol = self._protocol()
        if protocol is None:
            return
        if protocol.name == protocol_file.BUILTIN_NAME and protocol.author == "XSTARS":
            # Editing the built-in one starts the lab's own copy.
            from dataclasses import replace

            protocol = replace(protocol, name="My lab's BCA protocol", author="", skipped=[])
        ProtocolDialog(self._root, protocol, self._keep)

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
            "Import protocol", "\n".join(line for line in lines if line is not None)
            + "\n\nAdd it to your protocols?", parent=self._root,
        ):
            self._keep(protocol)

    def _on_export(self) -> None:
        protocol = self._protocol()
        if protocol is None:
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

    def _on_ok(self) -> None:
        if self._fit_result is None:
            return
        back = self._back_calc_var.get()
        loading = self._protocol() if back and self._loading_var.get() else None
        protocol_file.remember(self._protocol_var.get(), bool(self._loading_var.get()))
        self.result = StandardCurveConfig(
            fit_method=self._fit_result.method,
            fit_result=self._fit_result,
            back_calculate=back,
            loading=loading,
        )
        self._root.destroy()

    def _on_cancel(self) -> None:
        self.result = None
        self._root.destroy()
