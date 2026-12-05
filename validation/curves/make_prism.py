"""Write the curve-fit validation data for GraphPad Prism.

    uv run --no-project --with openpyxl --with pandas python validation/curves/make_prism.py \
        validation/curves validation/curves/prism

Writes curves.pzfx (one XY table per data set), curves.xlsx (the same, in
case Prism will not open the .pzfx) and analyses.csv (what to run in Prism).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

IC50 = "log(inhibitor) vs. response -- Variable slope (four parameters)"
ABSOLUTE = "Absolute IC50, X is log(concentration)"
FOUR_PL = "Sigmoidal, 4PL, X is concentration"
SPECIAL = "Dose-response - Special, X is log(concentration)"
# With Top = 100 and Baseline = 0, Prism's "Fifty" is 50: AbsoluteIC50 is
# where the curve crosses 50 %.
# (sheet suffix, equation family, equation, constraints, confidence intervals, tabs to save)
ANALYSES = {
    "ic50": [
        ("relative", "Dose-response - Inhibition", IC50, "Top = 100", "Symmetrical (asymptotic)", "main"),
        ("absolute", SPECIAL, ABSOLUTE, "Top = 100; Baseline = 0", "Symmetrical (asymptotic)", "main"),
    ],
    "elisa": [
        ("4PL", "Standard curves to interpolate", FOUR_PL, "none", "Symmetrical (asymptotic)", "main; interpolated"),
    ],
}
# Prism's default confidence intervals (profile likelihood), which XSTARS
# gives from 1.5.1. c2 absolute was run in the first round; the rest added
# for 1.5.1.
DEFAULT_CI = [
    (name, f"{kind} default CI", family, equation, constraints,
     "Asymmetrical (profile-likelihood), Prism's default", "main")
    for kind, family, equation, constraints in (
        ("absolute", SPECIAL, ABSOLUTE, "Top = 100; Baseline = 0"),
        ("relative", "Dose-response - Inhibition", IC50, "Top = 100"),
    )
    for name in ("c1", "c2", "c3")
]


def _d(value: float | None) -> str:
    return "<d/>" if value is None or pd.isna(value) else f"<d>{value!r}</d>"


def tables(folder: Path) -> list[dict]:
    found = []
    ic50 = pd.read_csv(folder / "ic50.csv")
    for name, x in ic50.groupby("dataset", sort=False):
        wide = x.pivot(index="log_conc", columns="well", values="viability").sort_index()
        found.append({"name": name, "kind": "ic50", "x_title": "log10 concentration (µM)",
                      "y_title": "Viability (%)", "x": wide.index.tolist(),
                      "y": [wide[c].tolist() for c in wide.columns]})
    elisa = pd.read_csv(folder / "elisa.csv")
    for name, x in elisa.groupby("dataset", sort=False):
        standards = x[x.kind == "standard"].pivot(index="conc", columns="well", values="od").sort_index()
        samples = x[x.kind != "standard"]
        columns = [standards[c].tolist() + ([None] * len(samples)) for c in standards.columns]
        columns[0][len(standards):] = samples.od.tolist()
        found.append({"name": name, "kind": "elisa", "x_title": "Concentration",
                      "y_title": "OD", "x": standards.index.tolist() + [None] * len(samples),
                      "y": columns, "row_titles": [""] * len(standards) + samples.kind.tolist()})
    return found


def write_pzfx(found: list[dict], path: Path) -> None:
    refs, blocks = [], []
    for index, table in enumerate(found):
        selected = ' Selected="1"' if index == 0 else ""
        refs.append(f'<Ref ID="Table{index}"{selected}/>')
        titles = ""
        if "row_titles" in table:
            titles = ('<RowTitlesColumn Width="60"><Subcolumn>'
                      + "".join(f"<d>{escape(t)}</d>" if t else "<d/>" for t in table["row_titles"])
                      + "</Subcolumn></RowTitlesColumn>")
        x = "".join(_d(v) for v in table["x"])
        ys = "".join("<Subcolumn>" + "".join(_d(v) for v in column) + "</Subcolumn>"
                     for column in table["y"])
        blocks.append(
            f'<Table ID="Table{index}" XFormat="numbers" YFormat="replicates" '
            f'Replicates="{len(table["y"])}" TableType="XY" EVFormat="AsteriskAfterNumber">'
            f"<Title>{escape(table['name'])}</Title>{titles}"
            f'<XColumn Width="120" Subcolumns="1" Decimals="4"><Title>{escape(table["x_title"])}</Title>'
            f"<Subcolumn>{x}</Subcolumn></XColumn>"
            f'<YColumn Width="240" Decimals="4" Subcolumns="{len(table["y"])}">'
            f"<Title>{escape(table['y_title'])}</Title>{ys}</YColumn></Table>"
        )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<GraphPadPrismFile PrismXMLVersion="5.00">\n'
        '<Created><OriginalVersion CreatedByProgram="GraphPad Prism" CreatedByVersion="6.0f.254" Login="" DateTime=""/></Created>\n'
        '<InfoSequence><Ref ID="Info0" Selected="1"/></InfoSequence>\n'
        '<Info ID="Info0"><Title>XSTARS curve validation</Title><Notes/></Info>\n'
        f"<TableSequence>{''.join(refs)}</TableSequence>\n"
        + "\n".join(blocks)
        + "\n</GraphPadPrismFile>\n",
        encoding="utf-8",
    )


def write_xlsx(found: list[dict], path: Path) -> None:
    book = Workbook()
    book.remove(book.active)
    for table in found:
        sheet = book.create_sheet(table["name"])
        heads = [table["x_title"]] + [f"{table['y_title']} {i + 1}" for i in range(len(table["y"]))]
        if "row_titles" in table:
            heads = ["Sample", *heads]
        sheet.append(heads)
        for i, x in enumerate(table["x"]):
            row = [x] + [column[i] for column in table["y"]]
            if "row_titles" in table:
                row = [table["row_titles"][i] or None, *row]
            sheet.append(row)
        for cell in sheet[1]:
            cell.font = Font(bold=True)
    book.save(path)


def write_analyses(found: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sheet", "data_table", "equation_family", "equation",
                         "constraints", "confidence_intervals", "save"])
        for table in found:
            for suffix, family, equation, constraints, ci, save in ANALYSES[table["kind"]]:
                writer.writerow([f"{table['name']} {suffix}", table["name"], family, equation,
                                 constraints, ci, save])
        for name, suffix, family, equation, constraints, ci, save in DEFAULT_CI:
            writer.writerow([f"{name} {suffix}", name, family, equation, constraints, ci, save])


def main() -> None:
    folder = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    found = tables(folder)
    write_pzfx(found, out / "curves.pzfx")
    write_xlsx(found, out / "curves.xlsx")
    write_analyses(found, out / "analyses.csv")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
