"""Long ↔ wide tables in Transform Data (from 1.8)."""

from __future__ import annotations

import gc
from contextlib import suppress
from importlib import import_module
from unittest import mock

import pandas as pd
import pytest

from xstars.application.analysis import reshape_selection
from xstars.application.contracts import (
    SCHEMA_VERSION,
    ContractError,
    SelectionPayload,
    TransformOptions,
)
from xstars.config import PrismConfig
from xstars.tools.reshape import (
    LONG_TO_WIDE,
    WIDE_TO_LONG,
    LongLayout,
    ReshapeChoice,
    first_column_is_names,
    guess_long_layout,
    long_to_wide,
    looks_long,
    reshape,
    wide_to_long,
)

ONE_FACTOR = [
    ["Group", "Value"],
    ["Ctrl", 1.0], ["Ctrl", 1.2], ["Drug", 2.0],
    ["Ctrl", 0.9], ["Drug", 2.2], ["Drug", None],
]
TWO_FACTOR = [["Day", "Genotype", "Value"]] + [
    [day, genotype, float(10 * d + 5 * g + r)]
    for d, day in enumerate(["D1", "D3"])
    for g, genotype in enumerate(["WT", "KO"])
    for r in range(3)
]
PAIRED = [["Mouse", "Time", "Value"]] + [
    [f"M{m}", time, float(10 * m + t)]
    for t, time in enumerate(["Pre", "Post"])
    for m in (3, 1, 2)
]
WB_LABELED = [
    ["Protein", "Ctrl", "Drug"],
    ["Actin", 1.1, 2.3], ["Actin", 1.4, 2.2],
    ["GAPDH", 0.5, 0.6], ["GAPDH", 0.55, 0.65],
]
WIDE = [["Ctrl", "Drug"], [1.0, 2.0], [1.1, None], [1.2, 2.2]]


# ----------------------------------------------------------------------
# Recognising a long table
# ----------------------------------------------------------------------


@pytest.mark.parametrize("table", [ONE_FACTOR, TWO_FACTOR, PAIRED])
def test_long_tables_are_recognised(table):
    assert looks_long(table)


@pytest.mark.parametrize("table", [WIDE, WB_LABELED, [["A"], [1.0]], []])
def test_wide_tables_are_not_long(table):
    assert not looks_long(table)


def test_a_numeric_factor_counts_when_its_numbers_repeat():
    dose = [["Dose", "Drug", "Value"]] + [
        [dose, drug, 1.0 + i] for i, (dose, drug) in enumerate(
            [(0, "A"), (0, "A"), (10, "A"), (10, "A"), (0, "B"), (0, "B"), (10, "B"), (10, "B")]
        )
    ]
    assert looks_long(dose)
    assert guess_long_layout(dose) == LongLayout(groups=1, values=2, rows=0)


# ----------------------------------------------------------------------
# Long → wide
# ----------------------------------------------------------------------


def test_one_factor_stacks_values_under_their_group_in_order():
    layout = guess_long_layout(ONE_FACTOR)
    assert layout == LongLayout(groups=0, values=1)
    assert long_to_wide(ONE_FACTOR, layout) == [
        ["Ctrl", "Drug"], [1.0, 2.0], [1.2, 2.2], [0.9, None],
    ]


def test_two_factors_give_the_grouped_chart_layout():
    layout = guess_long_layout(TWO_FACTOR)
    assert layout == LongLayout(groups=1, values=2, rows=0)
    wide = long_to_wide(TWO_FACTOR, layout)
    assert wide[0] == ["Day", "WT", "KO"]
    assert [row[0] for row in wide[1:]] == ["D1"] * 3 + ["D3"] * 3
    assert wide[1] == ["D1", 0.0, 5.0] and wide[4] == ["D3", 10.0, 15.0]


def test_an_id_column_keeps_pairs_on_one_row():
    layout = guess_long_layout(PAIRED)
    assert layout == LongLayout(groups=1, values=2, pair_by=0)
    assert long_to_wide(PAIRED, layout) == [
        ["Pre", "Post"], [30.0, 31.0], [10.0, 11.0], [20.0, 21.0],
    ]


def test_a_missing_partner_leaves_an_empty_cell():
    table = PAIRED[:-1]  # M2 has no Post value
    assert long_to_wide(table, LongLayout(groups=1, values=2, pair_by=0))[-1] == [20.0, None]


def test_numbers_as_group_names_read_as_whole_numbers():
    table = [["Dose", "OD"], [0.0, 1.0], [10.0, 0.5], [0.0, 1.1], [10.0, 0.4]]
    assert long_to_wide(table, LongLayout(groups=0, values=1)) == [
        ["0", "10"], [1.0, 0.5], [1.1, 0.4],
    ]


def test_long_to_wide_explains_what_is_wrong():
    with pytest.raises(ValueError, match="Mouse M1 has two values in Pre"):
        long_to_wide(PAIRED + [["M1", "Pre", 99.0]], LongLayout(groups=1, values=2, pair_by=0))
    with pytest.raises(ValueError, match="Row 3 has a value but no Group"):
        long_to_wide([["Group", "Value"], ["A", 1.0], [None, 2.0]], LongLayout(0, 1))
    with pytest.raises(ValueError, match="different column"):
        long_to_wide(ONE_FACTOR, LongLayout(groups=0, values=0))
    with pytest.raises(ValueError, match="outside"):
        long_to_wide(ONE_FACTOR, LongLayout(groups=0, values=5))
    with pytest.raises(ValueError, match="header row"):
        long_to_wide([["Group", "Value"]], LongLayout(0, 1))


# ----------------------------------------------------------------------
# Wide → long
# ----------------------------------------------------------------------


def test_wide_to_long_skips_empty_cells():
    assert wide_to_long(WIDE) == [
        ["Group", "Value"],
        ["Ctrl", 1.0], ["Ctrl", 1.1], ["Ctrl", 1.2],
        ["Drug", 2.0], ["Drug", 2.2],
    ]


def test_wide_to_long_numbers_rows_for_pairing():
    long = wide_to_long(WIDE, replicate=True)
    assert long[0] == ["Replicate", "Group", "Value"]
    assert long[4] == [1, "Drug", 2.0] and long[5] == [3, "Drug", 2.2]


def test_row_names_come_first_and_replicates_count_within_each_name():
    assert first_column_is_names(WB_LABELED) and not first_column_is_names(WIDE)
    long = wide_to_long(WB_LABELED, first_column_names=True, replicate=True)
    assert long[0] == ["Replicate", "Protein", "Group", "Value"]
    assert long[1:5] == [
        [1, "Actin", "Ctrl", 1.1], [2, "Actin", "Ctrl", 1.4],
        [1, "Actin", "Drug", 2.3], [2, "Actin", "Drug", 2.2],
    ]
    assert long[5] == [1, "GAPDH", "Ctrl", 0.5]


@pytest.mark.parametrize("wide", [WIDE, WB_LABELED])
def test_wide_long_wide_round_trip(wide):
    names = first_column_is_names(wide)
    long = wide_to_long(wide, first_column_names=names, replicate=True)
    assert looks_long(long)
    layout = guess_long_layout(long)
    assert layout.pair_by == 0
    back = long_to_wide(long, layout)
    if names:
        assert back == wide
    else:
        assert back == [["Ctrl", "Drug"], [1.0, 2.0], [1.1, None], [1.2, 2.2]]


def test_a_two_factor_long_table_survives_the_round_trip():
    layout = guess_long_layout(TWO_FACTOR)
    wide = long_to_wide(TWO_FACTOR, layout)
    long = wide_to_long(wide, first_column_names=True)
    assert long[0] == ["Day", "Group", "Value"]
    assert sorted(map(tuple, long[1:])) == sorted(map(tuple, TWO_FACTOR[1:]))


# ----------------------------------------------------------------------
# Hosts: writeback plan, contract, WPS worker, Excel
# ----------------------------------------------------------------------


def _selection(values):
    rows, columns = len(values), len(values[0])
    end = chr(ord("A") + columns - 1)
    return SelectionPayload(values=values, address=f"A1:{end}{rows}", sheet="Data")


def test_reshape_writes_a_title_and_splits_long_tables():
    wide = [[f"G{i}" for i in range(5)]] + [[float(r + i) for i in range(5)] for r in range(60)]
    result = reshape_selection(
        _selection(wide), ReshapeChoice(WIDE_TO_LONG), output_start_cell="B70"
    )
    tables = result.writeback_plan.tables
    assert tables[0].start_cell == "B70" and tables[0].values == [["Long Data"]]
    assert [t.start_cell for t in tables[1:]] == ["B71", "B271"]
    assert sum(len(t.values) for t in tables[1:]) == 301
    assert len(result.transformed_data) == 300
    assert "long table written (300 rows × 2 columns)" in result.writeback_plan.status_message


def test_transform_options_carry_the_reshape():
    choice = ReshapeChoice(LONG_TO_WIDE, layout=LongLayout(groups=1, values=2, pair_by=0))
    options = TransformOptions(reshape=choice)
    data = options.to_dict()
    assert data["reshape"]["layout"] == {"groups": 1, "values": 2, "rows": None, "pairBy": 0}
    assert TransformOptions.from_dict(data) == options
    assert TransformOptions.from_dict({"reshape": {"mode": WIDE_TO_LONG, "replicate": True}}) == (
        TransformOptions(reshape=ReshapeChoice(WIDE_TO_LONG, replicate=True))
    )
    for bad in (
        {"mode": "sideways"},
        {"mode": LONG_TO_WIDE},
        {"mode": WIDE_TO_LONG, "replicate": "yes"},
        {"mode": LONG_TO_WIDE, "layout": {"groups": -1, "values": 1}},
        {"mode": WIDE_TO_LONG, "extra": 1},
    ):
        with pytest.raises(ContractError):
            TransformOptions.from_dict({"reshape": bad})


def test_wps_worker_writes_the_reshaped_table(tmp_path):
    worker = import_module("xstars.application.worker")
    request = {
        "version": SCHEMA_VERSION,
        "command": "run_transform_only",
        "selection": {
            "version": SCHEMA_VERSION,
            "values": ONE_FACTOR,
            "address": "$A$1:$B$7",
            "sheet": "Data",
        },
        "config": {},
        "cancelPath": str((tmp_path / "cancel").resolve()),
    }
    seen = {}

    def choose(selection, config):
        seen["values"] = selection.values
        return config, TransformOptions(reshape=ReshapeChoice(LONG_TO_WIDE, layout=LongLayout(0, 1)))

    with mock.patch.object(worker.PrismConfig, "load", return_value=PrismConfig()):
        result = worker.execute_request(request, tmp_path, transform_dialog=choose)
    tables = result["writebackPlan"]["tables"]
    assert seen["values"] == ONE_FACTOR
    assert tables[0] == {"startCell": "A10", "values": [["Wide Data"]]}
    assert tables[1]["values"] == [["Ctrl", "Drug"], [1.0, 2.0], [1.2, 2.2], [0.9, None]]


def test_excel_writes_the_reshaped_table_under_the_selection():
    pytest.importorskip("xlwings")
    pytest.importorskip("tkinter")
    from xstars import main

    raw = pd.DataFrame(ONE_FACTOR[1:], columns=ONE_FACTOR[0])
    selection = mock.MagicMock()
    selection.options.return_value.value = raw
    selection.row, selection.column = 5, 3
    selection.rows.count = len(raw) + 1
    ranges: dict[object, mock.MagicMock] = {}
    sheet = mock.MagicMock()
    sheet.range.side_effect = lambda key: ranges.setdefault(key, mock.MagicMock())
    selection.sheet = sheet
    book = mock.MagicMock()
    book.selection = selection

    chosen = PrismConfig()
    chosen._reshape = ReshapeChoice(LONG_TO_WIDE, layout=LongLayout(0, 1))  # type: ignore[attr-defined]
    seen = {}

    def dialog(groups, sizes, *, base_config, table):
        seen["table"] = table
        return mock.Mock(show=mock.Mock(return_value=chosen))

    with (
        mock.patch.object(main, "TransformOnlyDialog", side_effect=dialog),
        mock.patch.object(PrismConfig, "load", return_value=PrismConfig()),
    ):
        main._run_transform_only_impl(book)
    assert seen["table"] == ONE_FACTOR
    assert ranges[(14, 3)].value == [["Wide Data"]]
    assert ranges[(15, 3)].value == [["Ctrl", "Drug"], [1.0, 2.0], [1.2, 2.2], [0.9, None]]
    assert "wide table written (3 rows × 2 columns)" in book.app.status_bar


# ----------------------------------------------------------------------
# The window
# ----------------------------------------------------------------------


@pytest.fixture
def window_for():
    tk = pytest.importorskip("tkinter")
    from xstars import ui_dialog

    roots = []

    def make(table, groups=("Value",)):
        try:
            root = ui_dialog.ttkb.Window(themename="cosmo") if ui_dialog.HAS_TTKB else tk.Tk()
        except tk.TclError as exc:
            pytest.skip(f"real Tk display unavailable: {exc}")
        root.withdraw()
        roots.append(root)
        window = ui_dialog.TransformOnlyDialog(
            list(groups), dict.fromkeys(groups, 3), base_config=PrismConfig(), table=table,
        )
        window._root = root
        window._build_ui()
        return window

    yield make
    for root in roots:
        with suppress(tk.TclError):
            root.destroy()
    gc.collect()


def _ok(window):
    with mock.patch.object(PrismConfig, "load", return_value=PrismConfig()):
        window._on_ok()
    return window.result


def test_window_opens_on_long_to_wide_for_a_long_table(window_for):
    window = window_for(TWO_FACTOR)
    assert window._mode_var.get() == LONG_TO_WIDE
    assert window._long_part.winfo_manager() and not window._preset_part.winfo_manager()
    assert window._summary_var.get() == "12 rows × 3 columns"
    assert {role: var.get() for role, var in window._long_vars.items()} == {
        "groups": "Genotype", "values": "Value", "rows": "Day", "pair_by": "(none)",
        "bio": "(none)", "tech": "(none)",
    }
    result = _ok(window)
    assert result._reshape == ReshapeChoice(LONG_TO_WIDE, layout=LongLayout(1, 2, rows=0))
    assert reshape(TWO_FACTOR, result._reshape)[0] == ["Day", "WT", "KO"]


def test_window_keeps_presets_first_for_wide_data(window_for):
    window = window_for(WIDE, groups=("Ctrl", "Drug"))
    assert window._mode_var.get() == "preset"
    assert window._preset_part.winfo_manager()
    assert window._summary_var.get() == "Ctrl: n=3  |  Drug: n=3"
    result = _ok(window)
    assert getattr(result, "_reshape", None) is None


def test_window_collects_wide_to_long(window_for):
    window = window_for(WB_LABELED, groups=("Ctrl", "Drug"))
    window._mode_var.set(WIDE_TO_LONG)
    assert window._wide_part.winfo_manager()
    assert window._names_var.get() is True
    window._replicate_var.set(True)
    assert _ok(window)._reshape == ReshapeChoice(
        WIDE_TO_LONG, first_column_names=True, replicate=True
    )


def test_window_refuses_one_column_for_two_roles(window_for):
    window = window_for(ONE_FACTOR)
    window._long_vars["values"].set("Group")
    with mock.patch("xstars.ui_dialog.messagebox.showwarning") as warn:
        assert _ok(window) is None
    assert "different column" in warn.call_args.args[1]


def test_window_without_a_table_is_the_old_preset_window(window_for):
    window = window_for(None, groups=("Ctrl", "Drug"))
    assert window._mode_var.get() == "preset" and window._preset_part.winfo_manager()


def test_template_examples_convert_as_their_text_says():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "build_templates.py"
    if not path.exists():
        pytest.skip("scripts/build_templates.py is not here")
    spec = importlib.util.spec_from_file_location("build_templates_reshape", path)
    builder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = builder
    spec.loader.exec_module(builder)
    blocks = {b.title: b for s in builder.SHEETS for b in s.blocks}

    def table(title):
        block = blocks[title]
        return [block.header] + block.rows

    two = table("Long table → wide (1.8)")
    assert looks_long(two) and guess_long_layout(two) == LongLayout(1, 2, rows=0)
    assert long_to_wide(two, guess_long_layout(two))[0] == ["Day", "WT", "KO"]
    paired = table("Paired long table → wide (1.8)")
    assert guess_long_layout(paired) == LongLayout(1, 2, pair_by=0)
    assert long_to_wide(paired, guess_long_layout(paired))[1] == [24.1, 21.9]
    wide = table("Wide table → long (1.8)")
    assert not looks_long(wide)
    assert wide_to_long(wide, replicate=True)[0] == ["Replicate", "Group", "Value"]


def test_dates_read_as_dates_in_names():
    from datetime import datetime

    table = [["Date", "Value"], [datetime(2026, 12, 1), 1.0], [datetime(2026, 12, 1), 2.0],
             [datetime(2026, 12, 8, 9, 30), 3.0]]
    assert long_to_wide(table, LongLayout(0, 1))[0] == ["2026-12-01", "2026-12-08 09:30:00"]


def test_excel_opens_the_window_for_a_table_only_a_reshape_reads():
    pytest.importorskip("xlwings")
    pytest.importorskip("tkinter")
    from xstars import main

    raw = pd.DataFrame([[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]], columns=["Ctrl", "Ctrl"])
    selection = mock.MagicMock()
    selection.options.return_value.value = raw
    selection.row, selection.column = 1, 1
    selection.rows.count = 4
    ranges: dict[object, mock.MagicMock] = {}
    sheet = mock.MagicMock()
    sheet.range.side_effect = lambda key: ranges.setdefault(key, mock.MagicMock())
    selection.sheet = sheet
    book = mock.MagicMock()
    book.selection = selection
    chosen = PrismConfig()
    chosen._reshape = ReshapeChoice(WIDE_TO_LONG)  # type: ignore[attr-defined]
    dialog = mock.Mock(return_value=mock.Mock(show=mock.Mock(return_value=chosen)))
    with (
        mock.patch.object(main, "TransformOnlyDialog", dialog),
        mock.patch.object(PrismConfig, "load", return_value=PrismConfig()),
    ):
        main._run_transform_only_impl(book)
    assert dialog.call_args.args[:2] == ([], {})
    assert ranges[(8, 1)].value[1:3] == [["Ctrl", 1.0], ["Ctrl", 1.1]]
    chosen._reshape = None  # type: ignore[attr-defined]
    with (
        mock.patch.object(main, "TransformOnlyDialog", dialog),
        mock.patch.object(PrismConfig, "load", return_value=PrismConfig()),
        pytest.raises(ValueError, match="cannot be read as groups"),
    ):
        main._run_transform_only_impl(book)


def test_biological_replicate_column_makes_a_superplot_wide_table():
    table = [
        ["Group", "Bio", "Value"],
        ["Ctrl", "C1", 1.0], ["Ctrl", "C1", 1.2],
        ["Ctrl", "C2", 2.0], ["Drug", "D1", 3.0], ["Drug", "D1", 3.2],
        ["Drug", "D2", 4.0],
    ]
    layout = guess_long_layout(table)
    assert layout.bio == 1 and layout.groups == 0
    wide = long_to_wide(table, layout)
    assert wide[0] == ["Ctrl", "Ctrl", "Drug", "Drug"]
    assert wide[1] == ["C1", "C2", "D1", "D2"]
    assert wide[2] == [1.0, 2.0, 3.0, 4.0]


def test_sample_ids_are_neither_groups_nor_pairs():
    table = [["Group", "Sample", "Value"]] + [
        [group, f"S{index}", float(index)]
        for index, group in enumerate(["Ctrl", "Ctrl", "Ctrl", "Drug", "Drug", "Drug"])
    ]
    assert looks_long(table)
    layout = guess_long_layout(table)
    assert layout.groups == 0 and layout.pair_by is None
    assert long_to_wide(table, layout) == [
        ["Ctrl", "Drug"], [0.0, 3.0], [1.0, 4.0], [2.0, 5.0],
    ]


def test_a_labeled_wide_table_of_counts_is_not_long():
    wt = [12, 15, 12, 13, 14, 15, 16, 18, 12, 13, 14, 15, 16, 17, 18, 17]
    counts = [["Day", "WT", "KO"]] + [
        [f"Day {1 + 2 * (i // 8)}", count, count + 9] for i, count in enumerate(wt)
    ]  # 7 different counts on 16 rows: repeats, but too many levels for a dose
    assert not looks_long(counts)
