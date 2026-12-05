"""Write the validation data for GraphPad Prism and the list of analyses to run.

    uv run --no-project --with openpyxl python validation/stats/make_prism.py \
        validation/stats/data.csv validation/stats/prism

Writes, into the output folder:
- validation_data.pzfx: one Column table per data set (open in Prism).
- validation_data.xlsx: the same tables, to paste if the .pzfx will not open.
- analyses.csv: every analysis to run in Prism, with its settings. Round 1
  (2026-12-02) covered the one-way ANOVA family on d1-d3 and p1-p2; round 2
  (2026-12-05) the two-group tests (t1-t4, w1-w2) and the exact P values of
  Kruskal-Wallis and Friedman (k1-k32, f1-f7).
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

# Round 2. Two groups: Analyze > t tests (and nonparametric tests).
TWO_UNPAIRED = [
    ("Welch t", "t tests", "Unpaired; Gaussian: yes; Unpaired t test with Welch's correction (do not assume equal SDs)", "", "", True),
    ("Student t", "t tests", "Unpaired; Gaussian: yes; Unpaired t test (assume both populations have the same SD)", "", "", True),
    ("Mann-Whitney", "t tests", "Unpaired; Gaussian: no; Mann-Whitney test", "", "", True),
]
TWO_PAIRED = [
    ("Paired t", "t tests", "Paired; Gaussian: yes; Paired t test", "", "", True),
    ("Wilcoxon", "t tests", "Paired; Gaussian: no; Wilcoxon matched-pairs signed rank test (rows with identical values: as Prism offers it)", "", "", True),
]
# w2 has three pairs with identical values: the other way of handling them
WILCOXON_OTHER = ("Wilcoxon other", "t tests", "As Wilcoxon, with the other choice for rows with identical values", "", "", True)
# Only the overall test: is the P exact, and where does Prism stop computing it exactly
KW_ONLY = [("KW", "One-way ANOVA", "No matching; Gaussian: no (Kruskal-Wallis)", "No multiple comparisons", "", True)]
FRIEDMAN_ONLY = [("Friedman", "One-way ANOVA", "Each row is matched; Gaussian: no (Friedman)", "No multiple comparisons", "", True)]


def analyses_for(name: str, entry: dict) -> tuple[int, list[tuple]]:
    """(round, analyses) for a data set, by its name."""
    kind = name[0]
    if kind == "d":
        return 1, UNPAIRED
    if kind == "p":
        return 1, PAIRED
    if kind == "t":
        return 2, TWO_UNPAIRED
    if kind == "w":
        return 2, TWO_PAIRED + ([WILCOXON_OTHER] if name == "w2" else [])
    if kind == "k":
        return 2, KW_ONLY
    if kind == "f":
        return 2, FRIEDMAN_ONLY
    raise ValueError(name)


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
                         "multiple_comparisons", "test", "priority", "round"])
        for round_ in (1, 2):
            for core_first in (True, False):
                for name, entry in sets.items():
                    number, analyses = analyses_for(name, entry)
                    if number != round_:
                        continue
                    for suffix, analysis, design, comparisons, test, core in analyses:
                        if core is core_first:
                            writer.writerow([f"{name} {suffix}", name, analysis, design, comparisons,
                                             test, "core" if core else "extra", round_])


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
