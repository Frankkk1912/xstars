"""Write the validation data for GraphPad Prism and the list of analyses to run.

    uv run --no-project --with openpyxl python validation/stats/make_prism.py \
        validation/stats/data.csv validation/stats/prism

Writes, into the output folder:
- validation_data.pzfx: one Column table per data set (open in Prism).
- validation_data.xlsx: the same tables, to paste if the .pzfx will not open.
- analyses.csv: every analysis to run in Prism, with its settings.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from openpyxl import Workbook
from openpyxl.styles import Font

# (sheet suffix, analysis, experimental design, multiple comparisons, test, core)
UNPAIRED = [
    ("Welch Games-Howell", "One-way ANOVA", "No matching; Gaussian: yes; equal SDs: no (Brown-Forsythe and Welch ANOVA)", "Every column with every other", "Games-Howell", True),
    ("Welch Dunnett T3", "One-way ANOVA", "No matching; Gaussian: yes; equal SDs: no (Brown-Forsythe and Welch ANOVA)", "Each column with the control (first) column", "Dunnett T3", True),
    ("ANOVA Tukey", "One-way ANOVA", "No matching; Gaussian: yes; equal SDs: yes (ordinary ANOVA)", "Every column with every other", "Tukey", True),
    ("ANOVA Dunnett", "One-way ANOVA", "No matching; Gaussian: yes; equal SDs: yes (ordinary ANOVA)", "Each column with the control (first) column", "Dunnett", True),
    ("KW Dunn", "One-way ANOVA", "No matching; Gaussian: no (Kruskal-Wallis)", "Every column with every other", "Dunn's", True),
    ("ANOVA Bonferroni", "One-way ANOVA", "No matching; Gaussian: yes; equal SDs: yes (ordinary ANOVA)", "Every column with every other", "Bonferroni", False),
    ("ANOVA Holm-Sidak ctrl", "One-way ANOVA", "No matching; Gaussian: yes; equal SDs: yes (ordinary ANOVA)", "Each column with the control (first) column", "Holm-Šídák", False),
    ("KW Dunn ctrl", "One-way ANOVA", "No matching; Gaussian: no (Kruskal-Wallis)", "Each column with the control (first) column", "Dunn's", False),
]
PAIRED = [
    ("RM Bonferroni", "One-way ANOVA", "Each row is matched; Gaussian: yes; sphericity: no (Geisser-Greenhouse)", "Every column with every other", "Bonferroni", True),
    ("Friedman Dunn", "One-way ANOVA", "Each row is matched; Gaussian: no (Friedman)", "Every column with every other", "Dunn's", True),
    ("RM Bonferroni ctrl", "One-way ANOVA", "Each row is matched; Gaussian: yes; sphericity: no (Geisser-Greenhouse)", "Each column with the control (first) column", "Bonferroni", False),
    ("Friedman Dunn ctrl", "One-way ANOVA", "Each row is matched; Gaussian: no (Friedman)", "Each column with the control (first) column", "Dunn's", False),
]


def read(path: str) -> dict[str, dict]:
    sets: dict[str, dict] = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            entry = sets.setdefault(
                row["dataset"], {"paired": row["paired"] == "True", "groups": defaultdict(dict)}
            )
            entry["groups"][row["group"]][int(row["subject"])] = float(row["value"])
    return sets


def column_values(entry: dict) -> tuple[list[str], list[list[float | None]], int]:
    groups = list(entry["groups"])
    rows = max(max(values) for values in entry["groups"].values())
    columns = [[entry["groups"][g].get(i) for i in range(1, rows + 1)] for g in groups]
    return groups, columns, rows


def write_pzfx(sets: dict[str, dict], path: Path) -> None:
    refs, tables = [], []
    for index, (name, entry) in enumerate(sets.items()):
        groups, columns, rows = column_values(entry)
        selected = ' Selected="1"' if index == 0 else ""
        refs.append(f'<Ref ID="Table{index}"{selected}/>')
        titles = "".join(
            f"<d>Subject {i}</d>" if entry["paired"] else "<d/>" for i in range(1, rows + 1)
        )
        ycols = "".join(
            f'<YColumn Width="120" Decimals="4" Subcolumns="1"><Title>{escape(g)}</Title><Subcolumn>'
            + "".join("<d/>" if v is None else f"<d>{v!r}</d>" for v in values)
            + "</Subcolumn></YColumn>"
            for g, values in zip(groups, columns)
        )
        tables.append(
            f'<Table ID="Table{index}" XFormat="none" TableType="OneWay" EVFormat="AsteriskAfterNumber">'
            f"<Title>{escape(name)}</Title>"
            f'<RowTitlesColumn Width="80"><Subcolumn>{titles}</Subcolumn></RowTitlesColumn>'
            f"{ycols}</Table>"
        )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<GraphPadPrismFile PrismXMLVersion="5.00">\n'
        '<Created><OriginalVersion CreatedByProgram="GraphPad Prism" CreatedByVersion="6.0f.254" Login="" DateTime=""/></Created>\n'
        '<InfoSequence><Ref ID="Info0" Selected="1"/></InfoSequence>\n'
        '<Info ID="Info0"><Title>XSTARS validation</Title><Notes/></Info>\n'
        f"<TableSequence>{''.join(refs)}</TableSequence>\n"
        + "\n".join(tables)
        + "\n</GraphPadPrismFile>\n",
        encoding="utf-8",
    )


def write_data_xlsx(sets: dict[str, dict], path: Path) -> None:
    book = Workbook()
    book.remove(book.active)
    for name, entry in sets.items():
        sheet = book.create_sheet(name)
        groups, columns, rows = column_values(entry)
        sheet.append(groups)
        for i in range(rows):
            sheet.append([column[i] for column in columns])
        for cell in sheet[1]:
            cell.font = Font(bold=True)
    book.save(path)


def write_analyses(sets: dict[str, dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sheet", "data_table", "analysis", "experimental_design",
                         "multiple_comparisons", "test", "priority"])
        for core_first in (True, False):
            for name, entry in sets.items():
                for suffix, analysis, design, comparisons, test, core in (
                    PAIRED if entry["paired"] else UNPAIRED
                ):
                    if core is core_first:
                        writer.writerow([f"{name} {suffix}", name, analysis, design,
                                         comparisons, test, "core" if core else "extra"])


def main() -> None:
    sets = read(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    write_pzfx(sets, out / "validation_data.pzfx")
    write_data_xlsx(sets, out / "validation_data.xlsx")
    write_analyses(sets, out / "analyses.csv")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
