"""Settings window for Kaplan–Meier survival analysis."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from typing import Any

from .config import ExperimentPreset, PrismConfig
from .survival import COX_UNSUPPORTED, read_survival_table

ttkb: Any
try:
    ttkb = import_module("ttkbootstrap")
    HAS_TTKB = True
except ImportError:
    ttkb = None
    HAS_TTKB = False


def _tk():
    import tkinter as tk
    return tk

_TEST_LABELS = {
    "Log-rank": "logrank",
    "Gehan–Breslow–Wilcoxon": "gehan_breslow_wilcoxon",
}
_PAIRWISE_LABELS = {
    "Holm": "holm",
    "Bonferroni": "bonferroni",
}


def _label_for(mapping: dict[str, str], value: str, default: str) -> str:
    for label, key in mapping.items():
        if key == value:
            return label
    return default


def describe_survival_table(rows: list[list[Any]], config: PrismConfig) -> str:
    """One line naming the layout and groups, or the read error."""
    try:
        table = read_survival_table(
            rows,
            event_code=int(config.survival_event_code),
            censor_code=int(config.survival_censor_code),
            time_unit=str(config.survival_time_unit or ""),
        )
    except ValueError as exc:
        return str(exc)
    layout = "Long table (Time / Event / Group)" if table.layout == "long" else "Prism survival table"
    counts = []
    for name in table.groups:
        members = [row for row in table.rows if row.group == name]
        events = sum(row.event for row in members)
        counts.append(f"{name}: n={len(members)}, events={events}")
    return f"{layout}. " + "; ".join(counts)


class SurvivalDialog:
    """Choose the survival test, coding and figure switches. Cox is not offered."""

    def __init__(
        self,
        rows: list[list[Any]],
        base_config: PrismConfig | None = None,
        *,
        selection_label: str | None = None,
    ) -> None:
        self.rows = [list(row) for row in rows]
        self.config = base_config if base_config is not None else PrismConfig.load()
        self.selection_label = selection_label or ""
        self.result: PrismConfig | None = None

    def show(self) -> PrismConfig | None:
        if HAS_TTKB:
            self._root = ttkb.Window(
                title="Survival — Analysis Settings",
                themename="cosmo",
                resizable=(False, True),
                minsize=(560, 520),
            )
        else:
            tk = _tk()
            self._root = tk.Tk()
            self._root.title("Survival — Analysis Settings")
            self._root.resizable(False, True)
            self._root.minsize(520, 480)
        self._build_ui()
        self._root.grab_set()
        self._root.wait_window()
        return self.result

    def _widget(self):
        if HAS_TTKB:
            return ttkb
        from tkinter import ttk
        return ttk

    def _build_ui(self) -> None:
        tk = _tk()
        ttk = self._widget()
        pad = {"padx": 12, "pady": 4}
        frame = ttk.Frame(self._root)
        frame.pack(fill="both", expand=True)

        ttk.Label(
            frame,
            text="Kaplan–Meier survival. Long Time / Event / Group tables and Prism survival tables are both read.",
            wraplength=520,
        ).pack(anchor="w", **pad)
        if self.selection_label:
            ttk.Label(frame, text=f"Selection: {self.selection_label}").pack(anchor="w", **pad)
        self._summary = ttk.Label(
            frame, text=describe_survival_table(self.rows, self.config), wraplength=520,
        )
        self._summary.pack(anchor="w", **pad)

        self.test_var = tk.StringVar(
            value=_label_for(_TEST_LABELS, self.config.survival_test, "Log-rank")
        )
        ttk.Label(frame, text="Comparison:").pack(anchor="w", padx=12, pady=(10, 0))
        ttk.Combobox(
            frame, textvariable=self.test_var, values=list(_TEST_LABELS), state="readonly", width=32,
        ).pack(anchor="w", **pad)
        ttk.Label(
            frame,
            text="Default is the log-rank test. Gehan–Breslow–Wilcoxon runs only when chosen.",
            wraplength=520,
        ).pack(anchor="w", **pad)

        codes = ttk.Frame(frame)
        codes.pack(anchor="w", fill="x", **pad)
        ttk.Label(codes, text="Event code:").grid(row=0, column=0, sticky="w")
        self.event_var = tk.StringVar(value=str(self.config.survival_event_code))
        ttk.Entry(codes, textvariable=self.event_var, width=6).grid(row=0, column=1, padx=(6, 16))
        ttk.Label(codes, text="Censor code:").grid(row=0, column=2, sticky="w")
        self.censor_var = tk.StringVar(value=str(self.config.survival_censor_code))
        ttk.Entry(codes, textvariable=self.censor_var, width=6).grid(row=0, column=3, padx=6)
        ttk.Label(
            frame, text="Default coding is 1 = event, 0 = censored. Other integers must be named here.",
            wraplength=520,
        ).pack(anchor="w", **pad)

        ttk.Label(frame, text="Time unit (optional):").pack(anchor="w", padx=12, pady=(8, 0))
        self.unit_var = tk.StringVar(value=self.config.survival_time_unit)
        ttk.Entry(frame, textvariable=self.unit_var, width=20).pack(anchor="w", **pad)

        self.pairwise_var = tk.StringVar(
            value=_label_for(_PAIRWISE_LABELS, self.config.survival_pairwise, "Holm")
        )
        ttk.Label(frame, text="Pairwise correction (3 or more groups, after a significant overall test):").pack(
            anchor="w", padx=12, pady=(8, 0)
        )
        ttk.Combobox(
            frame, textvariable=self.pairwise_var, values=list(_PAIRWISE_LABELS),
            state="readonly", width=16,
        ).pack(anchor="w", **pad)

        self.ci_var = tk.BooleanVar(value=bool(self.config.survival_ci_band))
        self.median_var = tk.BooleanVar(value=bool(self.config.survival_median_line))
        ttk.Checkbutton(
            frame, text="Draw 95% CI band (pointwise, not a simultaneous band)",
            variable=self.ci_var,
        ).pack(anchor="w", **pad)
        ttk.Checkbutton(
            frame, text="Draw median survival line when the median is defined",
            variable=self.median_var,
        ).pack(anchor="w", **pad)

        ttk.Label(frame, text=COX_UNSUPPORTED, wraplength=520).pack(anchor="w", padx=12, pady=(10, 4))

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", padx=12, pady=12)
        ttk.Button(buttons, text="Cancel", command=self._on_cancel).pack(side="right")
        ttk.Button(buttons, text="Run", command=self._on_run).pack(side="right", padx=(0, 8))
        self._root.protocol("WM_DELETE_WINDOW", self._on_cancel)

    def chosen_config(self) -> PrismConfig:
        """Settings from the current field values. Raises ValueError if a code is not an integer."""
        try:
            event_code = int(str(self.event_var.get()).strip())
            censor_code = int(str(self.censor_var.get()).strip())
        except ValueError as exc:
            raise ValueError("Event and censor codes must be integers.") from exc
        test = _TEST_LABELS.get(self.test_var.get(), "logrank")
        pairwise = _PAIRWISE_LABELS.get(self.pairwise_var.get(), "holm")
        return replace(
            self.config,
            experiment_preset=ExperimentPreset.NONE,
            survival_test=test,
            survival_event_code=event_code,
            survival_censor_code=censor_code,
            survival_time_unit=str(self.unit_var.get()).strip(),
            survival_pairwise=pairwise,
            survival_ci_band=bool(self.ci_var.get()),
            survival_median_line=bool(self.median_var.get()),
            survival_cox=False,
        )

    def _on_run(self) -> None:
        try:
            config = self.chosen_config()
            read_survival_table(
                self.rows,
                event_code=config.survival_event_code,
                censor_code=config.survival_censor_code,
                time_unit=config.survival_time_unit,
            )
        except ValueError as exc:
            self._show_error(str(exc))
            return
        self.result = config
        self._root.destroy()

    def _on_cancel(self) -> None:
        self.result = None
        self._root.destroy()

    def _show_error(self, message: str) -> None:
        try:
            from tkinter import messagebox
            messagebox.showerror("XSTARS", message, parent=self._root)
        except Exception:
            self._summary.configure(text=message)
