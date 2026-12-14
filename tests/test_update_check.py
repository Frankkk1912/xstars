"""Update notice: once a day, silent offline, only for newer releases."""

from __future__ import annotations

import json
import time

from xstars import update_check


def test_versions():
    assert update_check.parse_version("v1.7.0") == (1, 7, 0)
    assert update_check.parse_version("1.8.0-beta") is None
    assert update_check.is_newer("v1.10.0", "1.9.3")
    assert not update_check.is_newer("v1.7.0", "1.7.0")
    assert not update_check.is_newer("garbage", "1.7.0")


def test_check_remembers_and_waits_a_day(tmp_path):
    path = tmp_path / "state.json"
    calls = []

    def fetch():
        calls.append(1)
        return "v9.0.0", "https://github.com/Frankkk1912/xstars/releases/tag/v9.0.0"

    thread = update_check.start_background_check(path, fetch)
    thread.join(5)
    assert calls == [1]
    text, url = update_check.notice(path, current="1.7.0")
    assert "9.0.0 is available" in text and url.endswith("v9.0.0")
    assert update_check.start_background_check(path, fetch) is None  # not due yet
    assert update_check.due(path, now=time.time() + 25 * 3600)


def test_offline_is_silent_and_waits_a_day(tmp_path):
    path = tmp_path / "state.json"

    def offline():
        raise OSError("no network")

    update_check.check_now(path, offline)
    assert update_check.notice(path) is None
    assert not update_check.due(path)


def test_no_notice_when_current_or_url_is_odd(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"latest": update_check.__version__, "url": "x"}), encoding="utf-8")
    assert update_check.notice(path) is None
    path.write_text(json.dumps({"latest": "v99.0.0", "url": "https://evil.example/"}), encoding="utf-8")
    assert update_check.notice(path)[1] == update_check.RELEASES_PAGE


def test_setting_is_saved(tmp_path):
    from xstars.config import PrismConfig

    PrismConfig(check_updates=False).save(tmp_path / "s.json")
    assert PrismConfig.load(tmp_path / "s.json").check_updates is False
