"""Write the ratio-test data sets for GraphPad Prism and the analyses to run.

    python validation/wbratio/make_prism.py validation/wbratio/data.csv validation/wbratio/prism

Writes, into the output folder:
- wbratio.pzfx: Column tables, one row per membrane. Two groups: the ratios
  target ÷ loading control (table "rN"), for Prism's ratio paired t-test,
  which takes their logs itself. Three or more: the natural logs of the
  ratios (table "rN log"), for repeated-measures one-way ANOVA.
- analyses.csv: every analysis to run in Prism, with its settings.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

RM = "Each row is matched; Gaussian: yes; sphericity: no (Geisser-Greenhouse)"


def read(path: str) -> dict[str, dict[str, list[float]]]:
    """{data set: {group: [target ÷ reference per membrane, in membrane order]}}"""
    sets: dict[str, dict[str, dict[int, float]]] = {}
    with open(path, newline="") as handle:
        for line in csv.DictReader(handle):
            groups = sets.setdefault(line["dataset"], {})
            groups.setdefault(line["group"], {})[int(line["membrane"])] = (
                float(line["target"]) / float(line["reference"]))
    return {name: {g: [v[m] for m in sorted(v)] for g, v in groups.items()}
            for name, groups in sets.items()}


def tables(sets):
    for name, groups in sets.items():
        if len(groups) == 2:
            yield name, groups
        else:
            yield f"{name} log", {g: [math.log(v) for v in values] for g, values in groups.items()}


def write_pzfx(sets, path: Path) -> None:
    refs, out = [], []
    for index, (title, groups) in enumerate(tables(sets)):
        rows = len(next(iter(groups.values())))
        refs.append(f'<Ref ID="Table{index}"{" Selected=\"1\"" if index == 0 else ""}/>')
        titles = "".join(f"<d>Membrane {i}</d>" for i in range(1, rows + 1))
        ycols = "".join(
            f'<YColumn Width="120" Decimals="6" Subcolumns="1"><Title>{escape(g)}</Title><Subcolumn>'
            + "".join(f"<d>{v!r}</d>" for v in values) + "</Subcolumn></YColumn>"
            for g, values in groups.items()
        )
        out.append(
            f'<Table ID="Table{index}" XFormat="none" TableType="OneWay" EVFormat="AsteriskAfterNumber">'
            f"<Title>{escape(title)}</Title>"
            f'<RowTitlesColumn Width="100"><Subcolumn>{titles}</Subcolumn></RowTitlesColumn>'
            f"{ycols}</Table>"
        )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<GraphPadPrismFile PrismXMLVersion="5.00">\n'
        '<Created><OriginalVersion CreatedByProgram="GraphPad Prism" CreatedByVersion="6.0f.254" Login="" DateTime=""/></Created>\n'
        '<InfoSequence><Ref ID="Info0" Selected="1"/></InfoSequence>\n'
        '<Info ID="Info0"><Title>XSTARS ratio-test validation</Title><Notes/></Info>\n'
        f"<TableSequence>{''.join(refs)}</TableSequence>\n" + "\n".join(out)
        + "\n</GraphPadPrismFile>\n",
        encoding="utf-8",
    )


def write_analyses(sets, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sheet", "data_table", "analysis", "experimental_design",
                         "multiple_comparisons", "test"])
        for title, groups in tables(sets):
            if len(groups) == 2:
                writer.writerow([f"{title} ratio t", title, "t tests (and nonparametric tests)",
                                 "Paired; Gaussian: yes; ratio paired t test", "", "two-tailed"])
            else:
                writer.writerow([f"{title} RM Bonferroni ctrl", title,
                                 "One-way ANOVA (and nonparametric or mixed)", RM,
                                 "Each column with the control (first) column", "Bonferroni"])


def main() -> None:
    sets = read(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    write_pzfx(sets, out / "wbratio.pzfx")
    write_analyses(sets, out / "analyses.csv")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
