"""``xstars mcp install`` keeps everything else in the client's settings file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from xstars import mcp_install


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "Claude" / "claude_desktop_config.json"
    monkeypatch.setattr(mcp_install, "config_paths", lambda client: [path])
    return path


def test_adds_the_server_and_keeps_the_rest(config, capsys):
    config.parent.mkdir()
    before = '{"preferences": {"主题": "dark"}, "mcpServers": {"other": {"command": "x"}}}'
    config.write_text(before, encoding="utf-8")
    assert mcp_install.main([]) == 0
    data = json.loads(config.read_text(encoding="utf-8"))
    assert data["preferences"] == {"主题": "dark"}
    assert data["mcpServers"]["other"] == {"command": "x"}
    assert data["mcpServers"]["xstars"] == {
        "command": sys.executable, "args": ["-m", "xstars.cli", "mcp"]}
    (backup,) = config.parent.glob("*.bak")
    assert backup.read_text(encoding="utf-8") == before
    assert "open it again" in capsys.readouterr().out
    assert not list(config.parent.glob("*tmp"))


def test_creates_the_file_and_can_only_show(config, capsys):
    assert mcp_install.main(["--print", "--mode", "file"]) == 0
    assert '"--mode"' in capsys.readouterr().out and not config.exists()
    assert mcp_install.main(["--mode", "excel"]) == 0
    entry = json.loads(config.read_text(encoding="utf-8"))["mcpServers"]["xstars"]
    assert entry["args"][-2:] == ["--mode", "excel"]
    assert not list(config.parent.glob("*.bak"))


@pytest.mark.parametrize("text", ["{not json", "[]", '{"mcpServers": []}'])
def test_a_file_it_does_not_understand_is_left_alone(config, capsys, text):
    config.parent.mkdir()
    config.write_text(text, encoding="utf-8")
    assert mcp_install.main([]) == 1
    assert config.read_text(encoding="utf-8") == text
    assert "Nothing was changed" in capsys.readouterr().err


def test_command_for_each_kind_of_install(monkeypatch, tmp_path):
    uvx = tmp_path / ("uvx.exe" if sys.platform == "win32" else "uvx")
    uvx.write_text("")
    monkeypatch.setenv("UV", str(tmp_path / "uv"))
    monkeypatch.setattr(sys, "prefix", str(Path("/cache/uv/archive-v0/abc")))
    entry = mcp_install.server_entry("file")
    assert entry["command"] == str(uvx)
    assert entry["args"][2:] == ["--from", "xstars[mcp]", "xstars", "mcp", "--mode", "file"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "xstars.exe"))
    entry = mcp_install.server_entry("excel")
    assert Path(entry["command"]).name == "xstars-mcp.exe"
    assert entry["args"] == ["--mode", "excel"]


def test_both_versions_of_claude_on_windows(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    name = "claude_desktop_config.json"
    classic = tmp_path / "Roaming" / "Claude"
    assert mcp_install.config_paths("claude") == [classic / name]
    package = tmp_path / "Local/Packages/Claude_abc/LocalCache/Roaming/Claude"
    package.mkdir(parents=True)
    assert mcp_install.config_paths("claude") == [package / name]
    # Both are there and nothing tells which one is in use: both get the server.
    classic.mkdir(parents=True)
    assert mcp_install.main([]) == 0
    said = capsys.readouterr().out
    for folder in (package, classic):
        assert "xstars" in json.loads((folder / name).read_text(encoding="utf-8"))["mcpServers"]
        assert str(folder / name) in said
