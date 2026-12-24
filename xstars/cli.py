"""CLI entry point for frozen (PyInstaller) distribution.

VBA calls via Shell:
    Shell ExePath() & " run_quick " & Chr(34) & ActiveWorkbook.FullName & Chr(34), vbHide

This module:
  1. Reads the workbook path from argv and sets it as the mock caller
  2. Dispatches the command to the corresponding function in main.py
"""

from __future__ import annotations

import sys
from importlib import import_module

import pandas  # noqa: F401  # defensive prewarm: initialize pandas C-API before xlwings lazy-imports pandas


def _run_serve_mode(arguments: list[str]) -> int:
    import argparse

    service = import_module("xstars.wps_service")

    parser = argparse.ArgumentParser(prog="xstars serve")
    parser.add_argument("--port", type=int, default=service.DEFAULT_PORT)
    options = parser.parse_args(arguments)
    return service.serve(options.port)


def _run_worker_mode(arguments: list[str]) -> int:
    import argparse

    worker = import_module("xstars.application.worker")

    parser = argparse.ArgumentParser(prog="xstars worker")
    parser.add_argument("--request", required=True)
    parser.add_argument("--result", required=True)
    options = parser.parse_args(arguments)
    return worker.run_worker(options.request, options.result)


def _is_store_app() -> bool:
    return import_module("xstars.store_setup").is_packaged()


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "serve":
        raise SystemExit(_run_serve_mode(sys.argv[2:]))
    if mode == "worker":
        raise SystemExit(_run_worker_mode(sys.argv[2:]))
    if mode == "mcp":
        # MCP server for AI agents (needs the optional mcp package).
        raise SystemExit(import_module("xstars.mcp_server").main(sys.argv[2:]))
    if mode == "verify":
        # Reads files only: no Excel, no xlwings.
        raise SystemExit(import_module("xstars.verify").main(sys.argv[2:]))

    if mode == "setup" or (not mode and _is_store_app()):
        raise SystemExit(import_module("xstars.store_setup").main(sys.argv[2:]))

    if len(sys.argv) < 3:
        raise SystemExit(
            "Usage: xstars verify <figure> [workbook] [--search FOLDER]\n"
            "       xstars mcp   (MCP server for AI agents; pip install \"xstars[mcp]\")\n"
            "       xstars <command> <workbook_path>   (used by the Excel add-in)"
        )

    command = sys.argv[1].strip().strip('"').strip("'")
    workbook_path = sys.argv[2].strip().strip('"').strip("'")

    # Connect to the calling workbook and register it as Book.caller()
    xw = import_module("xlwings")

    book = xw.Book(workbook_path)
    book.set_mock_caller()

    from xstars import main as ep_main

    func = getattr(ep_main, command, None)
    if func is None:
        raise SystemExit(f"Unknown command: {command}")
    func()


def run() -> None:
    """Run :func:`main`, keeping a record of errors no popup reports."""
    try:
        main()
    except Exception as exc:
        import_module("xstars.error_log").log_error("CLI", f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    run()
