"""Compare XSTARS's two-way ANOVA with GraphPad Prism.

    PYTHONPATH=. python validation/twoway/compare_prism.py validation/twoway/data.csv validation/twoway/prism/raw validation/twoway/prism_comparison.csv

prism/raw holds one file per analysis in prism/analyses.csv, read out of the
Prism project at full precision by validation/prism_extract.py. Exits
non-zero when any number differs by more than its tolerance.
"""
import csv
import json
import sys
from pathlib import Path

import pandas as pd

from xstars.config import ComparisonMode, DataType, GroupedStats, PostHoc, PrismConfig
from xstars.two_way import analyze_grouped

data_path, raw_path, out_path = sys.argv[1:4]
data = pd.read_csv(data_path)

# Numbers agree to a relative 1e-9 (or 1e-13 absolute, for P values near
# zero), with one exception: Prism's Tukey P is accurate to about 1e-11, as
# R's ptukey is, and Prism reports nothing smaller than 1e-15.
DEFAULT = 1e-9
TUKEY_ABS = 1e-11

# Prism analysis -> XSTARS settings
SETTINGS = {
    "Tukey": {"comparisons": ComparisonMode.ALL_PAIRS},
    "Dunnett": {"comparisons": ComparisonMode.VS_CONTROL},
    "Bonferroni": {"comparisons": ComparisonMode.ALL_PAIRS, "posthoc": PostHoc.BONFERRONI},
    "Holm-Sidak": {"comparisons": ComparisonMode.ALL_PAIRS, "posthoc": PostHoc.HOLM_SIDAK},
    "rows Tukey": {"comparisons": ComparisonMode.ALL_PAIRS, "cluster_letters": True},
    # Two columns: one comparison in each row and all rows as one family.
    # Šídák is what XSTARS runs unless Bonferroni or Holm-Šídák is chosen.
    "Sidak": {"comparisons": ComparisonMode.ALL_PAIRS},
    "uncorrected": {"comparisons": ComparisonMode.ALL_PAIRS},
}


def table(name: str) -> pd.DataFrame:
    part = data[data["dataset"] == name]
    rows, columns = list(dict.fromkeys(part["row"])), list(dict.fromkeys(part["column"]))
    out = []
    for row in rows:
        cells = {c: part[(part["row"] == row) & (part["column"] == c)]["value"].tolist()
                 for c in columns}
        for i in range(max(len(v) for v in cells.values())):
            out.append([row] + [cells[c][i] if i < len(cells[c]) else None for c in columns])
    return pd.DataFrame(out, columns=["Row", *columns])


def pair(pairs, a, b):
    for p in pairs:
        if {p.group_a, p.group_b} == {a, b}:
            return p
    raise KeyError((a, b))


def student_t(found) -> float:
    """|t| from the statistic XSTARS reports (q = t * sqrt(2) for Tukey)."""
    return found.statistic / 2**0.5 if "Tukey" in found.test_name else abs(found.statistic)


rows, failed = [], 0


def check(sheet: str, what: str, where: str, ours: float, prism: float, absolute: float = 1e-13) -> None:
    global failed
    difference = abs(ours - prism)
    ok = difference <= max(DEFAULT * abs(prism), absolute)
    failed += not ok
    rows.append([sheet, what, where, ours, prism, difference, "ok" if ok else "FAIL"])
    if not ok:
        print("FAIL", rows[-1])


for path in sorted(Path(raw_path).glob("*.json")):
    prism = json.loads(path.read_text(encoding="utf-8"))
    sheet, name = prism["sheet"], prism["data_table"]
    suffix = sheet[len(name) + 1:]
    frame = table(name)
    settings = dict(SETTINGS[suffix])
    if suffix == "Dunnett":
        settings["control_group"] = str(frame.columns[1])
    config = PrismConfig(grouped_chart=True, grouped_stats=GroupedStats.TWO_WAY,
                         data_type=DataType.CONTINUOUS, **settings)
    grouped = analyze_grouped(frame, config).grouped

    if suffix in ("Tukey", "Sidak"):  # the ANOVA table is the same in every analysis of a table
        effects = dict(zip(("row", "column", "interaction"), grouped.effects, strict=True))
        for key, effect in effects.items():
            reference = prism["anova"][key]
            for what, ours in (("SS", effect.ss), ("DF", effect.df), ("F", effect.f), ("P", effect.p)):
                check(sheet, what, key, ours,
                      reference[{"SS": "ss", "DF": "df", "F": "f", "P": "p"}[what]])
        check(sheet, "SS", "residual", grouped.residual.ss, prism["anova"]["residual"]["ss"])
        check(sheet, "DF", "residual", grouped.residual.df, prism["anova"]["residual"]["df"])

    p_absolute = TUKEY_ABS if prism["method"] == "Tukey" else 1e-13
    for comparison in prism["comparisons"]:
        a, b = comparison["a"], comparison["b"]
        if suffix == "rows Tukey":
            found = pair(grouped.between, a["row"], b["row"])
            where = f"{a['row']} vs {b['row']}"
            cells = frame[frame["Row"] == a["row"]].drop(columns="Row")
            check(sheet, "marginal mean", a["row"], float(cells.mean().mean()), comparison["mean_a"])
        else:
            found = pair(grouped.cluster(a["row"]).pairs, a["col"], b["col"])
            where = f"{a['row']}: {a['col']} vs {b['col']}"
        check(sheet, "t", where, student_t(found),
              abs(comparison["difference"]) / comparison["se"])
        if suffix == "uncorrected":
            # Prism gives no adjusted P here. XSTARS always corrects: its Šídák
            # P is Prism's individual P raised over the family of all rows.
            family = len(prism["comparisons"])
            check(sheet, "P", where, found.p_value,
                  1 - (1 - comparison["p_individual"]) ** family)
        else:
            check(sheet, "P", where, found.p_value, comparison["p_adjusted"], p_absolute)

with open(out_path, "w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["sheet", "what", "where", "xstars", "prism", "difference", "status"])
    writer.writerows(rows)
worst: dict[tuple[str, str], float] = {}
for sheet, what, _where, _ours, reference, difference, _status in rows:
    kind = (sheet.split(" ", 1)[1], what)
    # P values near zero: the absolute difference is the meaningful one
    size = difference if what == "P" or not reference else difference / abs(reference)
    worst[kind] = max(worst.get(kind, 0.0), size)
for (analysis, what), value in sorted(worst.items()):
    how = "absolute" if what == "P" else "relative"
    print(f"{analysis:>12} {what:<14} largest {how} difference {value:.1e}")
print(f"{len(rows)} results compared, {failed} failed")
sys.exit(1 if failed else 0)
