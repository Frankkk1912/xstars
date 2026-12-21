"""The cross-repo contract: data fingerprint, figure metadata and public API."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from xstars import api
from xstars.application.contracts import SelectionPayload
from xstars.config import PrismConfig
from xstars.contract import case_table, check_analyses, check_fingerprints, load_cases
from xstars.fingerprint import (
    METADATA_KEY,
    canonical_cell,
    canonical_text,
    data_fingerprint,
    fingerprint,
)
from xstars.provenance import parse_metadata_text

# The pattern XLUMEN 0.5 searches chart files for (xlumen/core/charts.py).
XLUMEN_RE = re.compile(rf"{METADATA_KEY}\s*[:=]\s*([0-9a-fA-F]{{64}})", re.IGNORECASE)

WB_TABLE = load_cases("analysis")["cases"][2]["table"]


def test_fingerprint_cases_pass():
    assert check_fingerprints() == []


@pytest.mark.parametrize("case", load_cases("fingerprint")["cases"], ids=lambda c: c["name"])
def test_canonical_text_matches_the_hand_written_text(case):
    table = case_table(case)
    rows = table.replace("\r\n", "\n").split("\n") if isinstance(table, str) else None
    got = canonical_text([line.split("\t") for line in rows]) if rows else canonical_text(table)
    assert got == case["canonical_text"]


def test_xlumen_copy_and_excel_read_agree():
    by_name = {case["name"]: case["sha256"] for case in load_cases("fingerprint")["cases"]}
    assert by_name["xlumen_copy_full_precision"] == by_name["excel_read_15_digits"] == by_name["tsv_text"]
    assert by_name["labeled_numeric_headers_as_text"] == by_name["labeled_numeric_headers_as_numbers"]


def test_dataframe_rows_and_numpy_values_agree():
    frame = pd.DataFrame({"Control": [1.0, 2.0], "Drug": [3.5, float("nan")]})
    rows = [["Control", "Drug"], [1, 3.5], [2, None]]
    assert fingerprint(frame) == data_fingerprint(rows) == fingerprint("Control\tDrug\n1\t3.5\n2\t\n")
    assert canonical_cell(frame.iloc[0, 0]) == "1"


def test_empty_table_has_no_fingerprint():
    with pytest.raises(ValueError):
        data_fingerprint([[None, ""], ["", None]])
    with pytest.raises(TypeError):
        data_fingerprint("A\tB")  # text goes through fingerprint()


def test_analysis_cases_pass():
    assert check_analyses() == []


def test_analysis_cases_cover_letters_and_the_grouped_chart():
    cases = {case["name"]: case["analyses"][0] for case in load_cases("analysis")["cases"]}
    assert cases["generic_letters"]["letters"] == {"Control": "c", "Low": "c", "Mid": "b", "High": "a"}
    grouped = cases["grouped_two_way"]["grouped"]
    assert [effect["source"] for effect in grouped["effects"]] == ["Time", "Group", "Interaction"]
    assert grouped["between_letters"] == {"Day 1": "B", "Day 3": "A", "Day 7": "A"}


def test_analysis_check_reads_letters_and_the_anova_table():
    """A program that gets the new results wrong does not pass."""

    def wrong(table, preset, **options):
        result = api.analyze(table, preset, **options)
        for analysis in result.analyses:
            if analysis.stats.letters:
                analysis.stats.letters = {name: "a" for name in analysis.stats.letters}
            grouped = analysis.stats.grouped
            if grouped is not None:
                grouped.effects[0].f += 1.0
                grouped.within[0].letters = {}
        return result

    problems = check_analyses(wrong)
    assert any(problem.startswith("generic_letters/table: letters") for problem in problems)
    assert any("Time f" in problem for problem in problems)
    assert any(problem.startswith("grouped_two_way/table/Day 1: letters") for problem in problems)
    assert len(problems) == 3


def test_contract_command(capsys):
    from xstars.contract.__main__ import main

    assert main() == 0
    assert "contract 1: OK" in capsys.readouterr().out


# ---- public API ----


def test_analyze_labeled_compute_only():
    result = api.analyze(WB_TABLE, "wb", plot=False)
    assert result.labeled
    assert [a.name for a in result.analyses] == ["p-AKT"]
    target = result.target("p-AKT")
    assert target.figure is None
    assert list(target.stats_table.columns) == [
        "Group A", "Group B", "Test", "Statistic", "p-value", "Significance",
    ]
    assert target.settings.preset_control_group == "Control"
    assert result.fingerprint == fingerprint(WB_TABLE)
    assert target.provenance["data_sha256"] == result.fingerprint


def test_analyze_dataframe_matches_rows():
    frame = pd.DataFrame({"Control": [1.0, 1.2, 0.9], "Drug": [2.0, 2.3, 1.8]})
    from_frame = api.analyze(frame, plot=False)
    from_rows = api.analyze([["Control", "Drug"], [1.0, 2.0], [1.2, 2.3], [0.9, 1.8]], plot=False)
    assert from_frame.stats.p_values == from_rows.stats.p_values
    assert from_frame.fingerprint == from_rows.fingerprint
    assert from_frame.figure is None


def test_analyze_settings_and_errors():
    frame = pd.DataFrame({"A": [1.0, 1.2, 0.9], "B": [2.0, 2.3, 1.8]})
    welch = api.analyze(frame, plot=False, stats_method="welch")
    assert welch.stats.selection == "User"
    assert welch.analyses[0].provenance["test_choice"] == "user"
    with pytest.raises(TypeError):
        api.analyze(frame, plot=False, no_such_setting=1)
    with pytest.raises(ValueError):
        api.analyze(frame, plot=False, stats_method="magic")
    with pytest.raises(ValueError):
        api.analyze(frame, "western", plot=False)
    with pytest.raises(ValueError):
        api.analyze(frame, "elisa", plot=False)  # needs standards

def test_make_settings_ignores_saved_excel_settings(tmp_path, monkeypatch):
    saved = PrismConfig(y_label="Saved label")
    saved.save(tmp_path / "settings.json")
    monkeypatch.setattr("xstars.config.DEFAULT_SETTINGS_PATH", tmp_path / "settings.json")
    assert api.make_settings().y_label == PrismConfig().y_label


def test_data_sha256_is_never_saved_as_a_setting(tmp_path):
    path = tmp_path / "settings.json"
    PrismConfig(data_sha256="ab" * 32).save(path)
    assert "data_sha256" not in json.loads(path.read_text(encoding="utf-8"))
    assert PrismConfig.load(path).data_sha256 == ""


# ---- figure files ----


@pytest.mark.parametrize("suffix", ["png", "svg", "pdf", "tiff", "jpg"])
def test_saved_files_carry_fingerprint_and_provenance(tmp_path, suffix):
    result = api.analyze(WB_TABLE, "wb")
    figure = result.analyses[0].figure
    path = tmp_path / f"figure.{suffix}"
    api.save_figure(figure, str(path), dpi=72)
    if suffix == "png":
        with Image.open(path) as image:
            text = image.text
        assert text[METADATA_KEY] == result.fingerprint
        found = XLUMEN_RE.search(text["Description"])
        meta = parse_metadata_text(text["Description"])
    elif suffix in ("tiff", "jpg"):
        with Image.open(path) as image:
            description = image.getexif()[270]
        found = XLUMEN_RE.search(description)
        meta = parse_metadata_text(description)
    else:
        data = path.read_bytes().decode("latin-1")
        found = XLUMEN_RE.search(data)
        meta = {"data_sha256": found.group(1) if found else None}
    assert found and found.group(1) == result.fingerprint
    assert meta["data_sha256"] == result.fingerprint
    if "provenance" in meta:
        provenance = meta["provenance"]
        assert provenance["xstars_version"] == api.version()
        assert provenance["test"] == "One-way ANOVA + Dunnett"
        assert provenance["test_choice"] == "auto"
        assert provenance["preset"] == "wb"


def test_vector_text_stays_editable(tmp_path):
    figure = api.analyze(WB_TABLE, "wb").analyses[0].figure
    api.save_figure(figure, str(tmp_path / "f.svg"))
    api.save_figure(figure, str(tmp_path / "f.pdf"))
    svg = (tmp_path / "f.svg").read_text(encoding="utf-8")
    assert "<text" in svg and "p-AKT" in svg
    pdf = (tmp_path / "f.pdf").read_bytes()
    assert b"/FontFile2" in pdf and b"/Type3" not in pdf


def test_selection_payload_analysis_records_the_fingerprint():
    from xstars.application.analysis import analyze_selection

    payload = SelectionPayload(values=WB_TABLE, address="A1:D7", sheet="Sheet1")
    config = PrismConfig(experiment_preset=api._preset("wb"), preset_has_reference=True)
    result = analyze_selection(payload, config, output_start_cell="A9")
    assert all(t.render_config.data_sha256 == fingerprint(WB_TABLE) for t in result.target_results)


def test_rebuilt_artifact_keeps_the_fingerprint(tmp_path):
    from xstars import artifacts

    result = api.analyze([["A", "B"], [1.0, 2.0], [1.1, 2.2], [0.9, 1.9]])
    analysis = result.analyses[0]
    snapshot = artifacts._config_to_dict(analysis.settings)
    restored = artifacts._config_from_dict(snapshot)
    assert restored.data_sha256 == result.fingerprint
    snapshot.pop("data_sha256")  # an artifact saved by 1.6
    assert artifacts._config_from_dict(snapshot).data_sha256 == ""


def test_contract_docs_exist():
    root = Path(__file__).resolve().parent.parent / "docs" / "contract"
    for name in ("README.md", "data-fingerprint.md", "public-api.md", "figure-metadata.md"):
        assert (root / name).is_file(), name


def test_excel_read_frame_matches_the_xlumen_copy():
    pytest.importorskip("tkinter")
    pytest.importorskip("xlwings")
    from xstars.main import _frame_fingerprint

    # What xlwings returns for a pasted XLUMEN table read with header=1.
    raw = pd.DataFrame([["p-AKT", 12345.6789012346, 0.3], ["GAPDH", 2.0, 1.0]],
                       columns=["Label", 0.0, 10.0])
    copied = "Label\t0\t10\np-AKT\t12345.678901234567\t0.30000000000000004\nGAPDH\t2.0\t1.0\n"
    assert _frame_fingerprint(raw) == fingerprint(copied)
    raw.columns = ["None", "A", "B"]  # an empty header cell after str()
    assert _frame_fingerprint(raw) == fingerprint("\tA\tB\np-AKT\t12345.6789\t0.3\nGAPDH\t2\t1\n")


def test_worksheet_pictures_carry_the_fingerprint(tmp_path):
    """The PNG xlwings writes for sheet.pictures.add (Excel keeps its text chunks)."""
    from xstars.plot_engine import canvas_export_options

    result = api.analyze(WB_TABLE, "wb")
    figure = result.analyses[0].figure
    path = tmp_path / "picture.png"
    figure.savefig(path, **canvas_export_options(figure))  # what xlwings does
    with Image.open(path) as image:
        text = image.text
    assert text[METADATA_KEY] == result.fingerprint
    assert parse_metadata_text(text["Description"])["provenance"]["preset"] == "wb"
