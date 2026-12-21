"""Protocol files (docs/contract/protocol-file.md), from 1.8."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from xstars import api, protocol_file
from xstars.tools.protein_loading import LoadingProtocol

GOLDEN = Path(__file__).parent / "data" / "bca-default.xstars-protocol.json"
GOLDEN_CODE = "xp1-237195c060"


def payload(**changes):
    data = protocol_file.builtin()[0].payload()
    settings = changes.pop("settings", {})
    data["settings"].update(settings)
    data.update(changes)
    return data


def test_golden_file_reads_and_keeps_its_code():
    protocol = protocol_file.read(GOLDEN)
    assert protocol.kind == "bca-loading"
    assert protocol.name == protocol_file.BUILTIN_NAME
    assert protocol.skipped == []
    assert protocol.settings == LoadingProtocol()
    # Changing this code breaks every results sheet that names it.
    assert protocol.code() == GOLDEN_CODE
    assert protocol_file.builtin()[0].code() == GOLDEN_CODE


def test_round_trip(tmp_path):
    original = protocol_file.ProtocolFile(
        "bca-loading", "Lab 3 BCA", LoadingProtocol(target="mass", lanes=2, additive_name="DTT"),
        author="Lab 3", description="30 µg per lane",
    )
    path = protocol_file.write(original, tmp_path / protocol_file.file_name(original.name))
    again = protocol_file.read(path)
    assert again.settings == original.settings
    assert (again.name, again.author, again.description) == ("Lab 3 BCA", "Lab 3", "30 µg per lane")
    assert again.code() == original.code()


def test_code_ignores_name_author_and_number_spelling():
    a = protocol_file.loads(json.dumps(payload(name="A", author="x", settings={"dilution_factor": 5})))
    b = protocol_file.loads(json.dumps(payload(name="B", author="y", settings={"dilution_factor": 5.0})))
    c = protocol_file.loads(json.dumps(payload(settings={"dilution_factor": 10})))
    assert a.code() == b.code() == GOLDEN_CODE
    assert c.code() != a.code()


def test_unknown_keys_are_skipped_and_listed():
    protocol = protocol_file.loads(json.dumps(payload(homepage="x", settings={"plate": "96"})))
    assert protocol.skipped == ["homepage", "settings.plate"]
    assert protocol.code() == GOLDEN_CODE


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        json.dumps([1, 2]),
        json.dumps(payload(format="other")),
        json.dumps(payload(version=2)),
        json.dumps(payload(version="1")),
        json.dumps(payload(kind="elisa-plate")),
        json.dumps(payload(name="  ")),
        json.dumps(payload(name="x" * 81)),
        json.dumps(payload(description=3)),
        json.dumps(payload(settings={"dilution_factor": -1})),
        json.dumps(payload(settings={"buffer_strength": "5"})),
        json.dumps(payload(settings={"fit_method": {"a": 1}})),
        json.dumps({**payload(), "settings": "x"}),
    ],
)
def test_bad_files_are_refused(text):
    with pytest.raises(ValueError):
        protocol_file.loads(text)


def test_large_files_are_refused(tmp_path):
    big = payload()
    big["padding"] = "x" * (protocol_file.MAX_BYTES + 1)
    path = tmp_path / "big.json"
    path.write_text(json.dumps(big), encoding="utf-8")
    with pytest.raises(ValueError, match="too large"):
        protocol_file.read(path)


def test_file_name_is_safe():
    assert protocol_file.file_name("../../etc/passwd") == "etcpasswd" + protocol_file.SUFFIX
    assert protocol_file.file_name("...") == "protocol" + protocol_file.SUFFIX
    assert protocol_file.file_name("张老师组 BCA").endswith(protocol_file.SUFFIX)
    assert "/" not in protocol_file.file_name("a/b\\c:d")


def test_saved_protocols_and_builtin(tmp_path):
    assert [p.name for p in protocol_file.available(folder=tmp_path)] == [protocol_file.BUILTIN_NAME]
    mine = protocol_file.ProtocolFile("bca-loading", "Mine", LoadingProtocol(final_concentration=1.5))
    protocol_file.keep(mine, tmp_path)
    (tmp_path / ("broken" + protocol_file.SUFFIX)).write_text("{", encoding="utf-8")
    names = [p.name for p in protocol_file.available(folder=tmp_path)]
    assert names == [protocol_file.BUILTIN_NAME, "Mine"]
    # Keeping one with the built-in's name replaces it in the list
    protocol_file.keep(replace(mine, name=protocol_file.BUILTIN_NAME), tmp_path)
    chosen = {p.name: p for p in protocol_file.available(folder=tmp_path)}
    assert chosen[protocol_file.BUILTIN_NAME].settings.final_concentration == 1.5


def test_last_choice_is_remembered(tmp_path):
    path = tmp_path / "last.json"
    assert protocol_file.last(path) == ("", False)
    protocol_file.remember("Mine", True, path)
    assert protocol_file.last(path) == ("Mine", True)
    path.write_text("[]", encoding="utf-8")
    assert protocol_file.last(path) == ("", False)


def test_api_read_protocol_from_path_or_text():
    assert api.read_protocol(str(GOLDEN)).code() == GOLDEN_CODE
    assert api.read_protocol(GOLDEN.read_text(encoding="utf-8")).code() == GOLDEN_CODE


def test_api_loading_table():
    standards = [[0, 0.2, 0.4, 0.6, 0.8, 1.0], [0.1, 0.26, 0.42, 0.58, 0.74, 0.9]]
    samples = [["A", "B"], [0.58, 0.18], [0.58, 0.18]]
    table = api.loading_table(standards, samples, fit_method="linear")
    assert list(table["Sample"]) == ["A", "B"]
    assert table.loc[0, "Sample (µL)"] == 66.7
    assert "too dilute" in table.loc[1, "Note"]
    assert table.attrs["protocol_code"] == GOLDEN_CODE
    assert table.attrs["fit_method"] == "linear"

    matched = api.loading_table(standards, samples, {"match_lowest": True}, fit_method="linear")
    assert matched.loc[1, "Sample (µL)"] == 80.0
    with pytest.raises(ValueError, match="Unknown"):
        api.loading_table(standards, samples, {"plate": 96})
    with pytest.raises(ValueError):
        api.loading_table(standards, samples, {"dilution_factor": 0})


def test_names_that_make_the_same_file_name_keep_their_own_files(tmp_path):
    for name in ("Lab 3", "Lab-3", "lab 3"):
        protocol_file.keep(
            protocol_file.ProtocolFile("bca-loading", name, LoadingProtocol()), tmp_path
        )
    assert sorted(p.name for p in protocol_file.saved(folder=tmp_path)) == ["Lab 3", "Lab-3", "lab 3"]
    # the same name replaces its own file
    protocol_file.keep(
        protocol_file.ProtocolFile("bca-loading", "Lab-3", LoadingProtocol(lanes=2)), tmp_path
    )
    saved = {p.name: p for p in protocol_file.saved(folder=tmp_path)}
    assert len(saved) == 3 and saved["Lab-3"].settings.lanes == 2


def test_saving_again_updates_the_numbered_file(tmp_path):
    protocol_file.keep(protocol_file.ProtocolFile("bca-loading", "Lab 3", LoadingProtocol()), tmp_path)
    protocol_file.keep(protocol_file.ProtocolFile("bca-loading", "Lab-3", LoadingProtocol()), tmp_path)
    (tmp_path / ("Lab-3" + protocol_file.SUFFIX)).unlink()  # the first file goes away
    protocol_file.keep(
        protocol_file.ProtocolFile("bca-loading", "Lab-3", LoadingProtocol(lanes=3)), tmp_path
    )
    files = sorted(p.name for p in tmp_path.glob("*" + protocol_file.SUFFIX))
    assert files == ["Lab-3-2" + protocol_file.SUFFIX]  # updated in place, no stale copy
    assert protocol_file.saved(folder=tmp_path)[0].settings.lanes == 3
