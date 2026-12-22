"""Compare XSTARS's WB analysis with one membrane per row with GraphPad Prism.

    PYTHONPATH=. python validation/wbratio/compare_prism.py validation/wbratio/data.csv validation/wbratio/prism/raw validation/wbratio/prism_comparison.csv

prism/raw holds one file per analysis in prism/analyses.csv, read out of the
Prism project at full precision by validation/prism_extract.py. Prism gets
the ratios target ÷ loading control (two groups, its ratio paired t-test
takes the logs itself) or their natural logs (three or more groups,
repeated-measures one-way ANOVA with Geisser-Greenhouse, then each group vs
the control with Bonferroni). XSTARS gets the raw bands as a labeled table,
as in compare.py, and runs both normalizations. Exits non-zero when any
number differs by more than a relative 1e-9 (1e-13 absolute near zero).
"""
import csv
import json
import sys
from pathlib import Path

import pandas as pd

from xstars import api
from xstars.config import PostHoc, WBNormalize

data_path, raw_path, out_path = sys.argv[1:4]
data = pd.read_csv(data_path)
rows, failed = [], 0


def table(x: pd.DataFrame) -> list[list[object]]:
    groups = list(dict.fromkeys(x.group))
    wide = {col: x.pivot(index="membrane", columns="group", values=col)[groups]
            for col in ("target", "reference")}
    return ([["Label", *groups]]
            + [["Target", *r] for r in wide["target"].to_numpy().tolist()]
            + [["GAPDH", *r] for r in wide["reference"].to_numpy().tolist()])


def check(sheet, normalize, what, where, ours, prism, absolute=1e-13):
    global failed
    difference = abs(ours - prism)
    ok = difference <= max(1e-9 * abs(prism), absolute)
    failed += not ok
    rows.append([sheet, normalize.value, what, where, ours, prism, difference, "ok" if ok else "FAIL"])
    if not ok:
        print("FAIL", rows[-1])


for path in sorted(Path(raw_path).glob("*.json")):
    prism = json.loads(path.read_text(encoding="utf-8"))
    sheet = prism["sheet"]
    name = prism["data_table"].removesuffix(" log")
    x = data[data.dataset == name]
    control = next(iter(dict.fromkeys(x.group)))
    for normalize in WBNormalize:
        settings = dict(preset_wb_membranes=True, preset_control_group=control, preset_wb_normalize=normalize,
                        plot=False)
        if prism["settings"]["experimental_design"] == "RATIO_PAIRED_T_TEST":
            s = api.analyze(table(x), "wb", **settings).analyses[0].stats
            assert s.log_ratios and s.method == "Ratio paired t-test"
            test = prism["results"]["ratioPairedTTest"]
            check(sheet, normalize, "t", "", abs(s.pairs[0].statistic), test["t"])
            check(sheet, normalize, "P", "", s.pairs[0].p_value, test["pValue"]["value"])
        else:
            s = api.analyze(table(x), "wb", posthoc=PostHoc.BONFERRONI, **settings).analyses[0].stats
            assert s.log_ratios
            anova = prism["anova"]
            check(sheet, normalize, "F", "", s.omnibus_statistic, anova["f"])
            check(sheet, normalize, "GG epsilon", "", s.sphericity_epsilon, anova["gg_epsilon"])
            check(sheet, normalize, "P", "", s.omnibus_p, anova["p"])
            assert len(s.pairs) == len(prism["comparisons"])
            for comparison in prism["comparisons"]:
                a, b = comparison["a"], comparison["b"]
                (pair,) = [p for p in s.pairs if {p.group_a, p.group_b} == {a, b}]
                where = f"{a} vs {b}"
                check(sheet, normalize, "t", where, abs(pair.statistic), comparison["statistic"])
                check(sheet, normalize, "P", where, pair.p_value, comparison["p_adjusted"])

with open(out_path, "w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["sheet", "normalize", "what", "where", "xstars", "prism", "difference", "status"])
    writer.writerows(rows)
worst: dict[tuple[str, str], float] = {}
for sheet, _normalize, what, where, _ours, reference, difference, _status in rows:
    kind = (sheet.split(" ", 1)[1].removeprefix("log ") + (" pairs" if where else ""), what)
    size = difference if what == "P" or not reference else difference / abs(reference)
    worst[kind] = max(worst.get(kind, 0.0), size)
for (analysis, what), value in sorted(worst.items()):
    how = "absolute" if what == "P" else "relative"
    print(f"{analysis:>24} {what:<11} largest {how} difference {value:.1e}")
print(f"{len(rows)} results compared, {failed} failed")
sys.exit(1 if failed else 0)
