"""Tk window of the Loading Control Adjustment tool (from 1.9).

Shows each sample's loading control against the reference and what will be
changed, and asks how the next gel is loaded.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox
from typing import Any

try:
    import ttkbootstrap as ttkb

    HAS_TTKB = True
except ImportError:
    HAS_TTKB = False

from .. import protocol_file
from .loading_adjust import (
    MEDIAN,
    AdjustSettings,
    ControlSignals,
    adjust_loading,
    default_tolerance,
)

TITLE = "Loading Control Adjustment"
MEDIAN_LABEL = "Median sample"
FIELDS = (
    ("tolerance", "No change within (%)"),
    ("lane_volume", "Lane volume (µL)"),
    ("concentration", "Mix protein (µg/µL)"),
    ("max_volume", "Well holds (µL)"),
)
ROW, NAME, WIDTH = 22, 110, 420  # the preview, px
SPAN = 2.0  # relative signal at its right edge


def starting_settings(blots: int) -> AdjustSettings:
    """Defaults, with the mix as the BCA tool's last protocol makes it."""
    settings = AdjustSettings(tolerance=default_tolerance(blots))
    chosen = {p.name: p for p in protocol_file.available()}.get(protocol_file.last()[0])
    if chosen is not None:
        settings.concentration = float(f"{chosen.settings.concentration():.4g}")
        if chosen.settings.target == "mass":
            settings.lane_volume = float(chosen.settings.lane_volume)
            settings.max_volume = max(settings.max_volume, settings.lane_volume)
    return settings


class LoadingAdjustDialog:
    """Returns :class:`AdjustSettings`, or None when cancelled."""

    def __init__(self, signals: ControlSignals) -> None:
        self.signals = signals
        self.result: AdjustSettings | None = None

    def show(self) -> AdjustSettings | None:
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

        form = ttk.Labelframe(body, text="Next gel", padding=8)
        form.pack(fill="x")
        start = starting_settings(self.signals.blots)
        self._vars: dict[str, tk.StringVar] = {}
        ttk.Label(form, text="Reference").grid(row=0, column=0, sticky="w", pady=2)
        self._reference = tk.StringVar(value=MEDIAN_LABEL)
        self._reference_combo = ttk.Combobox(
            form, textvariable=self._reference, state="readonly", width=22,
            values=[MEDIAN_LABEL, *self.signals.samples],
        )
        self._reference_combo.grid(row=0, column=1, sticky="w", padx=(12, 0), pady=2)
        self._reference_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh())
        for row, (name, label) in enumerate(FIELDS, start=1):
            self._vars[name] = tk.StringVar(value=f"{getattr(start, name):g}")
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Entry(form, textvariable=self._vars[name], width=10).grid(
                row=row, column=1, sticky="w", padx=(12, 0), pady=2)
            self._vars[name].trace_add("write", lambda *_a: self._refresh())

        shown = ttk.Labelframe(body, text="Loading control ÷ reference", padding=8)
        shown.pack(fill="x", pady=(10, 0))
        count = len(self.signals.samples)
        frame = ttk.Frame(shown)
        frame.pack()
        self._plot = tk.Canvas(
            frame, width=WIDTH, height=ROW * min(count, 14), highlightthickness=0,
            background="white", scrollregion=(0, 0, WIDTH, ROW * count),
        )
        self._plot.pack(side="left")
        if count > 14:
            bar = ttk.Scrollbar(frame, command=self._plot.yview)
            bar.pack(side="right", fill="y")
            self._plot.configure(yscrollcommand=bar.set)
        self._status = ttk.Label(body, text="", wraplength=440, justify="left")
        self._status.pack(anchor="w", pady=(8, 0))

        bottom = ttk.Frame(root, padding=(14, 10, 14, 12))
        bottom.pack(fill="x")
        ttk.Button(bottom, text="OK", command=self._on_ok).pack(side="right", padx=(6, 0))
        ttk.Button(bottom, text="Cancel", command=self._on_cancel).pack(side="right")
        self._refresh()

    # -- settings --------------------------------------------------------------

    def read_settings(self) -> AdjustSettings:
        """The settings in the window; ValueError says what is wrong."""
        values: dict[str, Any] = {}
        for name, label in FIELDS:
            try:
                values[name] = float(self._vars[name].get().strip())
            except ValueError:
                raise ValueError(f"{label.split(' (')[0]} must be a number.") from None
        chosen = self._reference_combo.current()
        reference = MEDIAN if chosen <= 0 else self.signals.samples[chosen - 1]
        return AdjustSettings(reference=reference, **values).check()

    def _refresh(self) -> None:
        plot = self._plot
        plot.delete("all")
        try:
            settings = self.read_settings()
            table = adjust_loading(self.signals, settings)
        except ValueError as exc:
            self._status.configure(text=str(exc), foreground="#c4321c")
            return
        left, right = NAME, WIDTH - 110

        def across(value: float) -> float:
            return left + min(max(value, 0.0), SPAN) / SPAN * (right - left)

        rows = table.rows
        bottom = ROW * len(rows)
        edge = settings.tolerance / 100
        plot.create_rectangle(
            across(1 - edge), 0, across(1 + edge), bottom, fill="#dcebfb", outline="")
        plot.create_line(across(1), 0, across(1), bottom, fill="#444444")
        for index, row in enumerate(rows.itertuples(index=False)):
            signal = row[1]
            factor = row[list(rows.columns).index("Factor")]
            middle = ROW * index + ROW / 2
            name = str(row[0])
            plot.create_text(
                2, middle, anchor="w", text=name if len(name) <= 15 else name[:14] + "…")
            if signal is None or signal != signal:
                plot.create_text(right + 8, middle, anchor="w", text="no signal")
                continue
            kept = factor == 1.0
            colour = "#2780e3" if kept else "#c4321c"
            x = across(signal)
            plot.create_oval(x - 5, middle - 5, x + 5, middle + 5, fill=colour, outline="")
            if factor != factor or factor is None:
                text = f"{signal:.2f}   not loaded"
            else:
                text = f"{signal:.2f}" + ("" if kept else f"   × {factor:.2f}")
            plot.create_text(right + 8, middle, anchor="w", text=text)
        self._status.configure(
            text="\n".join(table.warnings), foreground="#c4321c" if table.warnings else "")

    # -- buttons ---------------------------------------------------------------

    def _on_ok(self) -> None:
        try:
            settings = self.read_settings()
            adjust_loading(self.signals, settings)
        except ValueError as exc:
            messagebox.showerror(TITLE, str(exc), parent=self._root)
            return
        self.result = settings
        self._root.destroy()

    def _on_cancel(self) -> None:
        self.result = None
        self._root.destroy()
