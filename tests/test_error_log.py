"""Errors that only flash by in a popup can be looked up afterwards."""

import json
from unittest.mock import patch

import pytest

from xstars import __version__, error_log


def test_entry_has_version_source_message_and_traceback(error_log_path):
    try:
        raise ValueError("bad range")
    except ValueError as exc:
        error_log.log_error("Excel", str(exc))
    text = error_log_path.read_text(encoding="utf-8")
    assert f"XSTARS {__version__} |" in text.splitlines()[0]
    assert text.splitlines()[0].endswith("| Excel")
    assert text.splitlines()[1] == "bad range"
    assert "Traceback" in text and "test_error_log.py" in text


def test_message_without_an_active_error_has_no_traceback(error_log_path):
    error_log.log_error("Excel", "选区无效")
    text = error_log_path.read_text(encoding="utf-8")
    assert "选区无效" in text
    assert "Traceback" not in text and "NoneType" not in text


def test_traceback_passed_as_the_message_is_not_repeated(error_log_path):
    import traceback

    try:
        raise RuntimeError("boom")
    except RuntimeError:
        error_log.log_error("Excel", traceback.format_exc())
    assert error_log_path.read_text(encoding="utf-8").count("Traceback") == 1


def test_log_is_rotated_once(error_log_path, monkeypatch):
    monkeypatch.setattr(error_log, "MAX_BYTES", 200)
    for index in range(10):
        error_log.log_error("Excel", f"entry {index} " + "x" * 100)
    old = error_log_path.with_name("error.log.1")
    assert sorted(p.name for p in error_log_path.parent.iterdir()) == [
        "error.log", "error.log.1",
    ]
    assert "entry 9" in error_log_path.read_text(encoding="utf-8") + old.read_text(
        encoding="utf-8"
    )


def test_logging_never_hides_the_real_error(monkeypatch, tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    monkeypatch.setattr(error_log, "DEFAULT_LOG_PATH", blocked / "logs" / "error.log")
    error_log.log_error("Excel", "message")


def test_wps_worker_errors_are_logged(error_log_path, tmp_path):
    from xstars.application import worker

    job = tmp_path / "job"
    job.mkdir()
    request, result = job / "request.json", job / "result.json"
    request.write_text("{}")

    def fail(_request, _directory):
        raise ValueError("Header 'siRNA-1' is not a concentration.")

    with patch.object(worker, "_controlled_paths", return_value=(request, result)), \
         patch.object(worker, "_read_request", return_value={}):
        worker.run_worker(request, result, executor=fail)
    assert "siRNA-1" in json.loads(result.read_text(encoding="utf-8"))["error"]["message"]
    text = error_log_path.read_text(encoding="utf-8")
    assert "| WPS" in text and "siRNA-1" in text


def test_cancelled_wps_jobs_are_not_logged(error_log_path, tmp_path):
    from xstars.application import worker

    request, result = tmp_path / "request.json", tmp_path / "result.json"

    def cancel(_request, _directory):
        raise worker.WorkerCancelled("cancelled")

    with patch.object(worker, "_controlled_paths", return_value=(request, result)), \
         patch.object(worker, "_read_request", return_value={}):
        worker.run_worker(request, result, executor=cancel)
    assert not error_log_path.exists()


def test_command_line_errors_are_logged_and_still_raised(error_log_path):
    from xstars import cli

    with patch.object(cli, "main", side_effect=RuntimeError("no workbook")), \
         pytest.raises(RuntimeError, match="no workbook"):
        cli.run()
    assert "| CLI" in error_log_path.read_text(encoding="utf-8")


def test_excel_popups_are_logged(error_log_path):
    pytest.importorskip("xlwings")
    pytest.importorskip("tkinter")
    from unittest.mock import MagicMock

    from xstars import main

    with patch("tkinter.messagebox.showerror"):
        main._show_error(MagicMock(), "Need at least 2 groups", parent_root=MagicMock())
    assert "Need at least 2 groups" in error_log_path.read_text(encoding="utf-8")
