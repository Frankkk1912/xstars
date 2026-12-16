"""From a saved figure back to the workbook: xstars.verify and `xstars verify`."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from xstars import api, verify
from xstars.fingerprint import canonical_cell
from xstars.provenance import source_location

openpyxl = pytest.importorskip("openpyxl")

ROOT = Path(__file__).resolve().parent.parent
TABLE = pd.DataFrame(
    {
        "Control": [1.0, 1.1, 0.9],
        "Drug (10 µM)": [2.0, 2.2, 1.9],
        "药物 B": [3.1, 2.9, 3.3],
    }
)


def _write_table(sheet, table: pd.DataFrame, row: int = 1, column: int = 1) -> None:
    for offset, name in enumerate(table.columns):
        sheet.cell(row, column + offset, name)
    for r, values in enumerate(table.itertuples(index=False), start=row + 1):
        for offset, value in enumerate(values):
            sheet.cell(r, column + offset, value)


def _workbook(path: Path, table: pd.DataFrame = TABLE, row: int = 3, column: int = 2) -> Path:
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Sheet1"
    sheet["A1"] = "notes"
    _write_table(sheet, table, row, column)
    other = book.create_sheet("其他")
    other["A1"] = "x"
    book.save(path)
    return path


@pytest.fixture(scope="module")
def analysis():
    return api.analyze(TABLE, source_workbook="data.xlsx", source_sheet="Sheet1",
                       source_range="B3:D6")


@pytest.fixture
def figure(analysis, tmp_path):
    path = tmp_path / "fig.png"
    api.save_figure(analysis.figure, str(path))
    return path


@pytest.mark.parametrize("suffix", ["png", "svg", "pdf", "tif", "jpg"])
def test_every_saved_format_reads_back(analysis, tmp_path, suffix):
    path = tmp_path / f"fig.{suffix}"
    api.save_figure(analysis.figure, str(path))
    info = api.read_figure(path)
    assert info.fingerprint == analysis.fingerprint
    assert info.rule == "xstars-fp-1"
    assert info.provenance["test"] == analysis.stats.method
    assert (info.source_workbook, info.source_sheet, info.source_range) == (
        "data.xlsx", "Sheet1", "B3:D6")
    result = api.verify_figure(path, _workbook(tmp_path / "data.xlsx"))
    assert result.ok and [str(match) for match in result.matches] == ["Sheet1!B3:D6"]


def test_source_location_keeps_no_folder_and_no_dollar_signs():
    assert source_location(r"C:\Users\me\lab\data.xlsx", " Sheet1 ", "$B$3:$D$6") == {
        "source_workbook": "data.xlsx", "source_sheet": "Sheet1", "source_range": "B3:D6"}
    assert source_location("/Users/me/data.xlsx")["source_workbook"] == "data.xlsx"
    figure = api.analyze(TABLE, source_workbook="/Users/me/data.xlsx").analyses[0]
    assert figure.provenance["source_workbook"] == "data.xlsx"
    assert "source_sheet" not in figure.provenance


def test_a_figure_without_the_record_still_finds_its_table(tmp_path):
    # As 1.7.0 betas wrote them: fingerprint only, no source fields.
    plain = api.analyze(TABLE)
    path = tmp_path / "fig.png"
    api.save_figure(plain.figure, str(path))
    assert api.read_figure(path).source_range == ""
    result = api.verify_figure(path, _workbook(tmp_path / "data.xlsx"))
    assert result.status == "match" and str(result.matches[0]) == "Sheet1!B3:D6"
    assert result.complete


def test_a_moved_table_is_found_and_the_old_place_is_named(figure, tmp_path):
    result = api.verify_figure(figure, _workbook(tmp_path / "data.xlsx", row=10, column=5))
    assert result.ok and str(result.matches[0]) == "Sheet1!E10:G13"
    assert any("no longer there" in note for note in result.notes)


def test_edited_data_is_changed_when_the_workbook_is_the_named_one(figure, tmp_path):
    edited = TABLE.copy()
    edited.iloc[0, 0] = 1.5
    result = api.verify_figure(figure, _workbook(tmp_path / "data.xlsx", edited))
    assert result.status == "changed" and not result.matches
    assert any("Sheet1!B3:D6" in note and "changed" in note for note in result.notes)
    other = api.verify_figure(figure, _workbook(tmp_path / "other.xlsx", edited))
    assert other.status == "no_match"


def test_a_picture_inside_the_workbook_ties_it_to_the_figure(figure, tmp_path):
    from openpyxl.drawing.image import Image

    edited = TABLE.copy()
    edited.iloc[1, 1] = 9.0
    path = _workbook(tmp_path / "renamed.xlsx", edited)
    book = openpyxl.load_workbook(path)
    book["Sheet1"].add_image(Image(str(figure)), "H2")
    book.save(path)
    result = api.verify_figure(figure, path)
    assert result.status == "changed" and result.pictures == 1


def test_sheet_and_range_narrow_the_check(figure, tmp_path):
    path = _workbook(tmp_path / "data.xlsx")
    assert api.verify_figure(figure, path, sheet="Sheet1", cell_range="B3:D6").ok
    assert api.verify_figure(figure, path, sheet="Sheet1", cell_range="$B$3:$D$20").ok
    assert api.verify_figure(figure, path, sheet="Sheet1", cell_range="B3:D5").status != "match"
    assert not api.verify_figure(figure, path, sheet="其他").ok
    with pytest.raises(api.VerifyError, match="no sheet named"):
        api.verify_figure(figure, path, sheet="Nope")
    with pytest.raises(api.VerifyError, match="A1 range"):
        api.verify_figure(figure, path, sheet="Sheet1", cell_range="everything")


def test_csv_and_tsv_tables(figure, tmp_path):
    csv_path = tmp_path / "data.csv"
    TABLE.to_csv(csv_path, index=False, encoding="utf-8-sig")
    result = api.verify_figure(figure, csv_path)
    assert result.ok and str(result.matches[0]) == "A1:C4"
    tsv_path = tmp_path / "data.tsv"
    TABLE.to_csv(tsv_path, index=False, sep="\t")
    assert api.verify_figure(figure, tsv_path).ok


def test_files_that_cannot_help(figure, tmp_path):
    from PIL import Image

    bare = tmp_path / "screenshot.png"
    Image.new("RGB", (4, 4)).save(bare)
    result = api.verify_figure(bare, _workbook(tmp_path / "data.xlsx"))
    assert result.status == "no_fingerprint" and "carries no" in result.describe()
    old = tmp_path / "old.xls"
    old.write_bytes(b"\xd0\xcf\x11\xe0")
    with pytest.raises(api.VerifyError, match="save an .xls workbook as .xlsx"):
        api.verify_figure(figure, old)
    broken = tmp_path / "broken.xlsx"
    broken.write_bytes(b"not a zip")
    with pytest.raises(api.VerifyError):
        api.verify_figure(figure, broken)
    with pytest.raises(api.VerifyError):
        api.read_figure(tmp_path / "missing.png")


def test_find_source_lists_matches_first(figure, tmp_path):
    folder = tmp_path / "lab"
    (folder / "sub").mkdir(parents=True)
    edited = TABLE.copy()
    edited.iloc[2, 2] = 0.0
    _workbook(folder / "data.xlsx", edited)  # the named workbook, since edited
    _workbook(folder / "sub" / "copy of data.xlsx")
    _workbook(folder / "unrelated.xlsx", TABLE * 2)
    shutil.copy(folder / "sub" / "copy of data.xlsx", folder / "~$lock.xlsx")
    (folder / "broken.xlsx").write_bytes(b"nope")
    results = api.find_source(figure, folder)
    assert [(Path(r.workbook).name, r.status) for r in results] == [
        ("copy of data.xlsx", "match"), ("data.xlsx", "changed")]
    assert api.find_source(figure, folder, recursive=False)[0].status == "changed"


def test_reader_agrees_with_openpyxl_on_the_templates_workbook():
    path = ROOT / "XSTARS_Templates.xlsx"
    sheets, _pictures = verify._read_workbook(path)
    book = openpyxl.load_workbook(path, data_only=True)
    assert [sheet.name for sheet in sheets] == book.sheetnames
    cells = 0
    for sheet in sheets:
        expected = {}
        for row in book[sheet.name].iter_rows():
            for cell in row:
                text = canonical_cell(cell.value)
                if text:
                    expected[(cell.row - 1, cell.column - 1)] = text
        assert sheet.cells == expected, sheet.name
        cells += len(expected)
    assert cells > 100


def test_dates_booleans_and_text_numbers_read_like_excel(tmp_path):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["when", "ok", "10", "n"])
    sheet.append([datetime(2026, 12, 9, 10, 30), True, "007", 0.30000000000000004])
    path = tmp_path / "types.xlsx"
    book.save(path)
    (only,), _ = verify._read_workbook(path)
    assert only.cells == {
        (0, 0): "when", (0, 1): "ok", (0, 2): "10", (0, 3): "n",
        (1, 0): "2026-12-09T10:30:00", (1, 1): "TRUE", (1, 2): "7", (1, 3): "0.3",
    }
    assert verify._range_fingerprint(only, (0, 0, 5, 9)) == api.fingerprint(
        [["when", "ok", "10", "n"], [datetime(2026, 12, 9, 10, 30), True, "007", 0.3]])


def test_command_line(figure, tmp_path, capsys):
    path = _workbook(tmp_path / "data.xlsx")
    assert verify.main([str(figure), str(path)]) == 0
    out = capsys.readouterr().out
    assert "MATCH: the data of fig.png is in data.xlsx, Sheet1!B3:D6." in out
    assert "drawn from: data.xlsx, Sheet1!B3:D6" in out

    assert verify.main([str(figure), str(path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["results"][0]["status"] == "match"
    assert data["results"][0]["matches"] == [{"sheet": "Sheet1", "range": "B3:D6"}]
    assert data["figure"]["provenance"]["source_sheet"] == "Sheet1"

    assert verify.main([str(figure), "--search", str(tmp_path)]) == 0
    assert "data.xlsx" in capsys.readouterr().out
    assert verify.main([str(figure)]) == 0  # only shows the record
    capsys.readouterr()
    assert verify.main([str(figure), str(_workbook(tmp_path / "x.xlsx", TABLE + 1))]) == 1
    assert "NO MATCH" in capsys.readouterr().out
    assert verify.main([str(figure), str(tmp_path / "missing.xlsx")]) == 2
    assert capsys.readouterr().out.startswith("Error:")


def test_cli_entry_point_runs_verify_without_excel(figure, tmp_path, monkeypatch, capsys):
    from xstars import cli

    monkeypatch.setattr("sys.argv", ["xstars", "verify", str(figure),
                                     str(_workbook(tmp_path / "data.xlsx"))])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 0
    assert "MATCH" in capsys.readouterr().out


def test_excel_selection_gives_file_name_sheet_and_range():
    pytest.importorskip("tkinter")
    pytest.importorskip("xlwings")
    from xstars import main

    def selection(fullname):
        book = SimpleNamespace(fullname=fullname)
        return SimpleNamespace(sheet=SimpleNamespace(name="WB", book=book), address="$A$1:$C$7")

    saved = main._selection_source(selection("/Users/me/Documents/blots.xlsx"))
    assert saved == {"source_workbook": "blots.xlsx", "source_sheet": "WB",
                     "source_range": "A1:C7"}
    # "Book1" names no file, so an unsaved workbook is left out.
    assert main._selection_source(selection("Book1"))["source_workbook"] == ""
    assert main._selection_source(object()) == source_location()

    config = api.make_settings()
    main._set_source(config, selection(r"C:\data\blots.xlsx"))
    assert (config.source_workbook, config.source_sheet, config.source_range) == (
        "blots.xlsx", "WB", "A1:C7")
    assert "source_workbook" not in config.to_dict()  # never saved as a default


def test_export_writes_the_current_workbook_name():
    pytest.importorskip("tkinter")
    pytest.importorskip("xlwings")
    from xstars import main
    from xstars.provenance import provenance_of

    figure = api.analyze(TABLE, source_sheet="Sheet1", source_range="A1:C4").figure
    main._refresh_source_workbook(figure, SimpleNamespace(fullname="/tmp/renamed.xlsx"))
    assert provenance_of(figure)["source_workbook"] == "renamed.xlsx"
    main._refresh_source_workbook(figure, SimpleNamespace(fullname="Book1"))
    assert provenance_of(figure)["source_workbook"] == "renamed.xlsx"


def test_wps_selection_records_sheet_and_range():
    from xstars.application.analysis import with_source
    from xstars.application.contracts import SelectionPayload

    values = [list(TABLE.columns)] + TABLE.values.tolist()
    selection = {"version": "1.0", "values": values, "address": "$B$3:$D$6",
                 "sheet": "Sheet1", "workbook": "data.xlsx"}
    # The service passes the selection on to its worker as a dict again.
    payload = SelectionPayload.from_dict(SelectionPayload.from_dict(selection).to_dict())
    config = with_source(api.make_settings(), payload)
    assert config.data_sha256 == api.fingerprint(TABLE)
    assert (config.source_workbook, config.source_sheet, config.source_range) == (
        "data.xlsx", "Sheet1", "B3:D6")
    # A workbook that was never saved has a name but no file.
    for unsaved in ("工作簿1", "Book1", ""):
        payload = SelectionPayload.from_dict({**selection, "workbook": unsaved})
        assert with_source(api.make_settings(), payload).source_workbook == ""
    del selection["workbook"]  # add-ins before 1.7 did not send it
    payload = SelectionPayload.from_dict(selection)
    assert "workbook" not in payload.to_dict()
    # A source the caller already set (the Excel add-in) is kept.
    kept = with_source(api.make_settings(source_sheet="WB", source_range="A1:C7"), payload)
    assert (kept.source_sheet, kept.source_range) == ("WB", "A1:C7")


def test_wps_export_writes_the_current_workbook_name(tmp_path):
    from xstars.application.analysis import analyze_selection
    from xstars.application.contracts import SelectionPayload
    from xstars.application.export import persist_render_payload, render_payload_export

    values = [list(TABLE.columns)] + TABLE.values.tolist()
    payload = SelectionPayload(values=values, address="A1:C4", sheet="Sheet1",
                               workbook="工作簿1")  # drawn before the first save
    result = analyze_selection(payload, api.make_settings(), output_start_cell="A7")
    assert result.render_config.source_workbook == ""
    picture_id = "XSTARS_20261216_abcdef123456"
    roots = {"artifacts_root": tmp_path / "artifacts", "exports_root": tmp_path / "exports"}
    persist_render_payload(picture_id, result.transformed_data, result.render_config, result.figure,
                           artifacts_root=roots["artifacts_root"])

    def exported(**extra):
        path = render_payload_export(picture_id, "png", 96, **roots, **extra)["path"]
        return api.read_figure(path)

    info = exported(workbook="saved later.xlsx")
    assert (info.source_workbook, info.source_sheet, info.source_range) == (
        "saved later.xlsx", "Sheet1", "A1:C4")
    assert info.fingerprint == api.fingerprint(TABLE)
    assert exported(workbook="工作簿1").source_workbook == ""  # still unsaved
    assert exported().source_workbook == ""  # an add-in that sends no name
