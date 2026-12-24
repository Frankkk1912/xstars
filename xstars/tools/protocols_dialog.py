"""The Protocols window (from 1.8): every protocol on this computer, of any kind.

Opens from its own ribbon button (Tools → Protocols) and from the last item of
a tool's protocol list. It edits, imports, exports, duplicates and deletes
protocols; Edit… is the same window as in the tool. Protocols describe
experiments only: how figures look is set in the Figure menus.
"""

from __future__ import annotations

import tkinter as tk
import webbrowser
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

try:
    import ttkbootstrap as ttkb

    HAS_TTKB = True
except ImportError:
    HAS_TTKB = False

from .. import protocol_file
from ..protocol_file import KIND_LABELS, ProtocolFile
from .protocol_dialog import EditProtocolDialog, center_on, close_modal

TITLE = "XSTARS Protocols"
COMMUNITY_URL = "https://github.com/Frankkk1912/xstars-community"  # protocols users share


def details(protocol: ProtocolFile) -> str:
    """What a protocol is and does, for the window and the import question."""
    source = [KIND_LABELS.get(protocol.kind, protocol.kind)]
    if protocol.author:
        source.append(f"by {protocol.author}")
    source += [protocol.license, protocol.code()]
    lines = [" · ".join(source), "", *protocol.settings.summary()]
    if protocol.description:
        lines += ["", protocol.description]
    return "\n".join(lines)


class ProtocolsDialog:
    """The window. With *parent* it opens over that window; *on_close* gets the
    name of the protocol imported or made with Edit… last, or "": looking
    around, copying and deleting never change which protocol the tool uses. Without *parent*,
    :meth:`show` runs it alone."""

    def __init__(
        self, parent: tk.Misc | None = None, *, chosen: str = "",
        on_close: Callable[[str], None] | None = None,
    ) -> None:
        self.parent = parent
        self.on_close = on_close
        self._chosen = chosen  # the one the tool uses
        self._added = ""
        self._items: dict[str, ProtocolFile] = {}  # tree item -> protocol
        if parent is not None:
            self.window: tk.Misc = tk.Toplevel(parent)
            self.window.transient(parent.winfo_toplevel())
            self._build_ui()
            center_on(self.window, parent)
            self.window.grab_set()

    def show(self) -> None:
        if HAS_TTKB:
            self.window = ttkb.Window(title=TITLE, themename="cosmo")
        else:
            self.window = tk.Tk()
        self._build_ui()
        self.window.mainloop()

    # -- layout ----------------------------------------------------------------

    def _build_ui(self) -> None:
        window = self.window
        window.title(TITLE)
        window.protocol("WM_DELETE_WINDOW", self._on_done)
        body = ttk.Frame(window, padding=12)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self._tree = ttk.Treeview(left, show="tree", selectmode="browse", height=14)
        self._tree.column("#0", width=400)
        scroll = ttk.Scrollbar(left, orient="vertical", command=self._tree.yview)
        self._tree.configure(yscrollcommand=scroll.set)
        self._tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self._tree.bind("<<TreeviewSelect>>", lambda _e: self._on_select())

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        self._name = ttk.Label(right, text="", wraplength=400, font=("TkDefaultFont", 13, "bold"))
        self._name.pack(anchor="w")
        # A text box, so a long description scrolls instead of growing the window.
        self._details = tk.Text(
            right, width=56, height=12, wrap="word", state="disabled",
            relief="flat", highlightthickness=0, font="TkDefaultFont",
        )
        self._details.pack(fill="both", expand=True, pady=(6, 8))
        actions = ttk.Frame(right)
        actions.pack(fill="x")
        self.buttons: dict[str, ttk.Button] = {}
        for label, command in (
            ("Edit…", self._on_edit), ("Import…", self._on_import), ("Export…", self._on_export),
            ("Duplicate", self._on_duplicate), ("Delete", self._on_delete),
        ):
            button = ttk.Button(actions, text=label, command=command)
            button.pack(side="left", padx=(0, 6))
            self.buttons[label] = button

        bottom = ttk.Frame(window, padding=(12, 0, 12, 12))
        bottom.pack(fill="x")
        self.buttons["Community protocols…"] = ttk.Button(
            bottom, text="Community protocols…", command=lambda: webbrowser.open(COMMUNITY_URL))
        self.buttons["Community protocols…"].pack(side="left")
        ttk.Button(bottom, text="Done", command=self._on_done).pack(side="right")
        self._load(self._chosen)
        window.resizable(False, False)

    # -- the list ----------------------------------------------------------------

    def _load(self, chosen: str = "") -> None:
        self._tree.delete(*self._tree.get_children())
        self._items = {}
        select = ""
        for kind in protocol_file.KINDS:
            group = self._tree.insert("", "end", text=KIND_LABELS.get(kind, kind), open=True)
            for protocol in protocol_file.available(kind):
                item = self._tree.insert(group, "end", text=protocol.name)
                self._items[item] = protocol
                if not select or protocol.name == chosen:
                    select = item
        if select:
            self._tree.selection_set(select)
            self._tree.see(select)
        self._on_select()

    def selected(self) -> ProtocolFile | None:
        """The protocol chosen in the list (None on a group's heading)."""
        chosen = self._tree.selection()
        return self._items.get(chosen[0]) if chosen else None

    def _is_saved(self, protocol: ProtocolFile) -> bool:
        return protocol.name in {p.name for p in protocol_file.saved(protocol.kind)}

    def _on_select(self) -> None:
        protocol = self.selected()
        self._name.configure(text=protocol.name if protocol else "")
        self._details.configure(state="normal")
        self._details.delete("1.0", "end")
        self._details.insert("1.0", details(protocol) if protocol else "")
        self._details.configure(state="disabled")
        for label in ("Edit…", "Export…", "Duplicate"):
            self.buttons[label].configure(state="normal" if protocol else "disabled")
        # The built-in protocol has no file to delete.
        deletable = protocol is not None and self._is_saved(protocol)
        self.buttons["Delete"].configure(state="normal" if deletable else "disabled")

    # -- buttons -----------------------------------------------------------------

    def _error(self, title: str, message: str) -> None:
        messagebox.showerror(title, message, parent=self.window)

    def _keep(self, protocol: ProtocolFile) -> bool:
        try:
            protocol_file.keep(protocol)
        except (OSError, ValueError) as exc:
            self._error("Protocols", f"Could not save the protocol: {exc}")
            return False
        self._load(protocol.name)
        return True

    def _on_edit(self) -> None:
        protocol = self.selected()
        if protocol is not None:
            self._editor = EditProtocolDialog(self.window, protocol, on_save=self._on_edited)

    def _on_edited(self, protocol: ProtocolFile) -> None:
        before = self.selected()
        if self._keep(protocol) and (before is None or before.name != protocol.name):
            self._added = protocol.name  # a new protocol is there to be used

    def _on_import(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.window, title="Import a protocol",
            filetypes=[("XSTARS protocol", "*.json"), ("All files", "*.*")],
        )
        if path:
            self.import_file(path)

    def import_file(self, path: str | Path) -> None:
        """Read a protocol file, show what it does and add it when confirmed."""
        try:
            protocol = protocol_file.read(path)
        except (OSError, ValueError) as exc:
            self._error("Import protocol", str(exc))
            return
        there = {p.name: p for p in protocol_file.available(protocol.kind)}
        same = there.get(protocol.name)
        if same is not None and same.payload() == protocol.payload():
            self._already_here(protocol, f"You already have '{protocol.name}'.")
            return
        note = ""
        if protocol.name in {p.name for p in protocol_file.builtin(protocol.kind)}:
            if same is not None and same.code() == protocol.code():
                self._already_here(protocol, f"'{protocol.name}' comes with XSTARS.")
                return
            # Never let a file stand in for the built-in protocol.
            protocol = replace(protocol, name=protocol_file.free_name(protocol.name, set(there)))
        elif same is not None:
            note = "\n\nThis replaces your protocol with the same name."
        skipped = (
            "\n\nSkipped (made by a newer XSTARS): " + ", ".join(protocol.skipped)
            if protocol.skipped else ""
        )
        if messagebox.askyesno(
            "Import protocol",
            f"{protocol.name}\n{details(protocol)}{skipped}{note}\n\nAdd it to your protocols?",
            parent=self.window,
        ):
            if self._keep(replace(protocol, skipped=[])):
                self._added = protocol.name

    def _already_here(self, protocol: ProtocolFile, message: str) -> None:
        """Nothing to add, but importing it still chooses it."""
        messagebox.showinfo("Import protocol", message, parent=self.window)
        self._load(protocol.name)
        self._added = protocol.name

    def _on_export(self) -> None:
        protocol = self.selected()
        if protocol is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self.window, title="Export the protocol",
            initialfile=protocol_file.file_name(protocol.name),
            defaultextension=".json", filetypes=[("XSTARS protocol", "*.json")],
        )
        if not path:
            return
        try:
            protocol_file.write(protocol, Path(path))
        except (OSError, ValueError) as exc:
            self._error("Export protocol", str(exc))

    def _on_duplicate(self) -> None:
        protocol = self.selected()
        if protocol is None:
            return
        taken = {p.name for p in protocol_file.available(protocol.kind)}
        name = protocol_file.free_name(protocol.name[:75] + " copy", taken)
        # A copy of the built-in protocol is the user's, not XSTARS's.
        author = protocol.author if self._is_saved(protocol) else ""
        self._keep(replace(protocol, name=name, author=author, created_with=""))

    def _on_delete(self) -> None:
        protocol = self.selected()
        if protocol is None or not self._is_saved(protocol):
            return
        if not messagebox.askyesno(
            "Delete protocol",
            f"Delete '{protocol.name}' from this computer?\n\n"
            "This cannot be undone. Export it first to keep a copy.",
            parent=self.window,
        ):
            return
        try:
            protocol_file.remove(protocol)
        except OSError as exc:
            self._error("Delete protocol", f"Could not delete the protocol: {exc}")
        self._load(self._chosen)

    def _on_done(self) -> None:
        if self.parent is None:
            self.window.destroy()
        else:
            close_modal(self.window, self.parent)
        if self.on_close is not None:
            self.on_close(self._added)
