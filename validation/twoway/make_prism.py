"""Write the two-factor validation data for GraphPad Prism and the analyses to run.

    python validation/twoway/make_prism.py validation/twoway/data.csv validation/twoway/prism

Writes, into the output folder:
- twoway.pzfx: one Grouped table per data set (open in Prism). Rows are the
  row factor, columns the column factor, replicates side by side in
  subcolumns. Cells with fewer values than the largest cell are left empty.
- analyses.csv: every analysis to run in Prism, with its settings.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from xml.sax.saxutils import escape

WITHIN = "Within each row, compare columns (simple effects within rows)"
EACH = "Compare each cell mean with the other cell mean in that row"
# What Prism offers for a table with two columns: one comparison in each row,
# and all rows as one family.
TWO = "Compare each cell mean with the other cell mean in that row."
ONE_FAMILY = "One family for all the comparisons (Prism offers nothing else)"
# (sheet suffix, what to compare, which comparisons, test, data sets it is run on)
ANALYSES = [
    ("Tukey", WITHIN, EACH, "Tukey", ("b2", "b3", "u1", "u2", "n1", "s1")),
    ("Dunnett", WITHIN, "Compare each cell mean with the control cell mean on that row", "Dunnett",
     ("b2", "b3", "u1", "u2", "n1", "s1")),
    ("Bonferroni", WITHIN, EACH, "Bonferroni", ("b2", "u2")),
    ("Holm-Sidak", WITHIN, EACH, "Holm-Šídák", ("b2", "u2")),
    ("rows Tukey", "Compare row means (main row effect)", "Compare each row mean with every other row mean",
     "Tukey", ("b2", "b3", "u2", "u3", "n1")),
    ("Sidak", TWO, ONE_FAMILY, "Šídák (Prism's choice)", ("b1", "u3")),
    ("Bonferroni", TWO, ONE_FAMILY, "Bonferroni", ("b1",)),
    ("Holm-Sidak", TWO, ONE_FAMILY, "Holm-Šídák", ("u3",)),
    ("uncorrected", TWO, ONE_FAMILY, "Don't correct for multiple comparisons (Fisher's LSD)",
     ("b1", "u3")),
]


def read(path: str) -> dict[str, dict]:
    """{data set: {"rows": [...], "columns": [...], "cells": {(row, column): [values]}}}"""
    sets: dict[str, dict] = {}
    with open(path, newline="") as handle:
        for line in csv.DictReader(handle):
            entry = sets.setdefault(line["dataset"], {"rows": [], "columns": [], "cells": {}})
            for key, level in (("rows", line["row"]), ("columns", line["column"])):
                if level not in entry[key]:
                    entry[key].append(level)
            entry["cells"].setdefault((line["row"], line["column"]), []).append(float(line["value"]))
    return sets


def write_pzfx(sets: dict[str, dict], path: Path) -> None:
    refs, tables = [], []
    for index, (name, entry) in enumerate(sets.items()):
        replicates = max(len(values) for values in entry["cells"].values())
        selected = ' Selected="1"' if index == 0 else ""
        refs.append(f'<Ref ID="Table{index}"{selected}/>')
        titles = "".join(f"<d>{escape(row)}</d>" for row in entry["rows"])
        ycols = []
        for column in entry["columns"]:
            subcolumns = []
            for rep in range(replicates):
                cells = []
                for row in entry["rows"]:
                    values = entry["cells"][(row, column)]
                    cells.append(f"<d>{values[rep]!r}</d>" if rep < len(values) else "<d/>")
                subcolumns.append("<Subcolumn>" + "".join(cells) + "</Subcolumn>")
            ycols.append(
                f'<YColumn Width="{60 * replicates}" Decimals="4" Subcolumns="{replicates}">'
                f"<Title>{escape(column)}</Title>" + "".join(subcolumns) + "</YColumn>"
            )
        tables.append(
            f'<Table ID="Table{index}" XFormat="none" YFormat="replicates" Replicates="{replicates}" '
            f'TableType="TwoWay" EVFormat="AsteriskAfterNumber">'
            f"<Title>{escape(name)}</Title>"
            f'<RowTitlesColumn Width="80"><Subcolumn>{titles}</Subcolumn></RowTitlesColumn>'
            + "".join(ycols) + "</Table>"
        )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<GraphPadPrismFile PrismXMLVersion="5.00">\n'
        '<Created><OriginalVersion CreatedByProgram="GraphPad Prism" CreatedByVersion="6.0f.254" Login="" DateTime=""/></Created>\n'
        '<InfoSequence><Ref ID="Info0" Selected="1"/></InfoSequence>\n'
        '<Info ID="Info0"><Title>XSTARS two-way validation</Title><Notes/></Info>\n'
        f"<TableSequence>{''.join(refs)}</TableSequence>\n"
        + "\n".join(tables)
        + "\n</GraphPadPrismFile>\n",
        encoding="utf-8",
    )


def write_analyses(sets: dict[str, dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sheet", "data_table", "analysis", "model", "what_to_compare",
                         "comparisons", "test"])
        for suffix, what, comparisons, test, only in ANALYSES:
            for name in sets:
                if name in only:
                    writer.writerow([f"{name} {suffix}", name, "Two-way ANOVA",
                                     "No matching; full model (interaction)", what, comparisons, test])


def main() -> None:
    sets = read(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    write_pzfx(sets, out / "twoway.pzfx")
    write_analyses(sets, out / "analyses.csv")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
