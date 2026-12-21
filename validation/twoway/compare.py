"""Compare XSTARS's two-way ANOVA with R on every data set.

    PYTHONPATH=. python validation/twoway/compare.py validation/twoway/data.csv validation/twoway/r_ref.csv validation/twoway/comparison.csv

Exits non-zero when any number differs by more than its tolerance or any
letter differs.
"""
import csv
import sys

import pandas as pd

from xstars.config import AnnotationFormat, ComparisonMode, GroupedStats, PostHoc, PrismConfig
from xstars.two_way import analyze_grouped

data_path, ref_path, out_path = sys.argv[1:4]
data = pd.read_csv(data_path)
with open(ref_path, encoding="utf-8") as handle:
    reference = list(csv.DictReader(handle))

# Numbers agree to a relative 1e-9, with two exceptions. R's ptukey is
# accurate to about 1e-11 for very small P values, and Dunnett's P in R
# comes from mvtnorm's randomised quadrature (about 1e-4).
DEFAULT = 1e-9
TUKEY_ABS = 1e-11
DUNNETT_ABS = 2e-4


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


def run(name: str, **settings):
    config = PrismConfig(grouped_chart=True, grouped_stats=GroupedStats.TWO_WAY, **settings)
    return analyze_grouped(table(name), config)


results: dict[tuple[str, str], object] = {}


def result(name: str, kind: str):
    key = (name, kind)
    if key not in results:
        control = str(table(name).columns[1])
        results[key] = {
            "tukey": lambda: run(name, comparisons=ComparisonMode.ALL_PAIRS,
                                 annotation_format=AnnotationFormat.LETTERS),
            "bonferroni": lambda: run(name, comparisons=ComparisonMode.ALL_PAIRS,
                                      posthoc=PostHoc.BONFERRONI),
            "holm_sidak": lambda: run(name, comparisons=ComparisonMode.ALL_PAIRS,
                                      posthoc=PostHoc.HOLM_SIDAK),
            "dunnett": lambda: run(name, comparisons=ComparisonMode.VS_CONTROL,
                                   control_group=control),
        }[kind]()
    return results[key]


def pair(pairs, a, b):
    for p in pairs:
        if {p.group_a, p.group_b} == {a, b}:
            return p
    raise KeyError((a, b))


rows, failed = [], 0
for ref in reference:
    name, test, cluster, a, b = (ref[k] for k in ("dataset", "test", "cluster", "a", "b"))
    grouped = result(name, "tukey").grouped
    expected: object = float(ref["value"])
    if "=" in test:  # letters
        test, expected = test.split("=")
        ours: object = (
            grouped.cluster(cluster).letters[a] if test == "within_letters"
            else grouped.between_letters[a]
        )
        ok = ours == expected
        difference = ""
    else:
        if test in ("ss", "df", "F", "p", "partial_eta2"):
            effects = dict(zip(("row", "column", "row:column"), grouped.effects, strict=True))
            effect = grouped.residual if cluster == "residual" else effects[cluster]
            ours = {"ss": effect.ss, "df": effect.df, "F": effect.f, "p": effect.p,
                    "partial_eta2": effect.partial_eta2}[test]
        elif test == "within_t":
            # XSTARS reports q for Tukey (t = q / sqrt(2)) and t otherwise
            found = pair(grouped.cluster(cluster).pairs, a, b)
            ours = found.statistic / 2**0.5 if found.test_name == "Tukey" else abs(found.statistic)
            expected = abs(float(ref["value"]))
        elif test == "within_tukey_p":
            ours = pair(grouped.cluster(cluster).pairs, a, b).p_value
        elif test in ("within_bonferroni_p", "within_holm_sidak_p", "within_dunnett_p"):
            kind = test[len("within_"):-2]
            ours = pair(result(name, kind).grouped.cluster(cluster).pairs, a, b).p_value
        elif test.startswith("across_"):
            # Two columns: the rows together are one family. Šídák is what Auto
            # gives, whether all pairs or the control are compared.
            kind = test[len("across_"):-2]
            runs = ("tukey", "dunnett") if kind == "sidak" else (kind,)
            values = [pair(result(name, k).grouped.cluster(cluster).pairs, a, b).p_value
                      for k in runs]
            ours = max(values, key=lambda value: abs(value - expected))
        elif test == "between_t":
            ours = pair(grouped.between, a, b).statistic / 2**0.5
            expected = abs(float(ref["value"]))
        elif test == "between_tukey_p":
            ours = pair(grouped.between, a, b).p_value
        elif test == "between_mean":
            cells = table(name)
            part = cells[cells["Row"] == a].drop(columns="Row")
            ours = float(part.mean().mean())
        else:
            raise SystemExit(f"unknown test {test}")
        difference = abs(ours - expected)
        if test == "within_dunnett_p":
            ok = difference <= DUNNETT_ABS
        elif test.endswith("tukey_p"):
            ok = difference <= max(TUKEY_ABS, DEFAULT * expected)
        else:
            ok = difference <= DEFAULT * max(abs(expected), 1e-300) or difference <= 1e-13
    failed += not ok
    rows.append([name, test, cluster, a, b, ours, expected, difference, "ok" if ok else "FAIL"])
    if not ok:
        print("FAIL", rows[-1])

with open(out_path, "w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["dataset", "test", "cluster", "a", "b", "xstars", "r", "difference", "status"])
    writer.writerows(rows)
print(f"{len(rows)} results compared, {failed} failed")
sys.exit(1 if failed else 0)
