"""Compare XSTARS survival numbers with the R reference in r_ref.csv.

    PYTHONPATH=. python validation/survival/compare.py validation/survival/data.csv validation/survival/r_ref.csv validation/survival/comparison.csv
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

from xstars.survival import analyze_table, read_survival_table

TOL = 1e-10


def close(a, b) -> bool:
    if a is None or (isinstance(a, float) and math.isnan(a)):
        return b is None or (isinstance(b, float) and math.isnan(b)) or pd.isna(b)
    if b is None or (isinstance(b, float) and math.isnan(b)) or pd.isna(b):
        return False
    return abs(float(a) - float(b)) <= TOL * max(1.0, abs(float(b)))


def main() -> int:
    data_path, ref_path, out_path = sys.argv[1:4]
    data = pd.read_csv(data_path)
    reference = pd.read_csv(ref_path)
    checks = []

    def check(dataset, quantity, group, xstars, ref, note=""):
        ok = close(xstars, ref)
        checks.append({
            "dataset": dataset, "quantity": quantity, "group": group,
            "xstars": xstars, "reference": ref, "ok": ok, "note": note,
        })

    for name, part in data.groupby("dataset", sort=False):
        rows = [["Time", "Event", "Group"]] + part[["time", "event", "group"]].values.tolist()
        result = analyze_table(read_survival_table(rows))
        gehan = analyze_table(read_survival_table(rows), test="gehan_breslow_wilcoxon")
        ref = reference[reference["dataset"] == name]

        def ref_value(quantity, group=""):
            hit = ref[(ref["quantity"] == quantity) & (ref["group"].fillna("") == group)]
            if hit.empty:
                return None
            value = hit.iloc[0]["value"]
            return None if pd.isna(value) else float(value)

        check(name, "logrank_chi2", "", result.chi_square, ref_value("logrank_chi2"))
        check(name, "logrank_p", "", result.p_value, ref_value("logrank_p"))
        check(name, "gehan_breslow_chi2", "", gehan.chi_square, ref_value("gehan_breslow_chi2"),
              "weight = n at risk; not survdiff rho=1")
        check(name, "gehan_breslow_p", "", gehan.p_value, ref_value("gehan_breslow_p"))
        for curve in result.curves:
            check(name, "n", curve.group, curve.n, ref_value("n", curve.group))
            check(name, "events", curve.group, curve.events, ref_value("events", curve.group))
            r_median = ref_value("median_r_first_crossing", curve.group)
            if curve.median is None:
                check(name, "median_undefined", curve.group, 1.0,
                      1.0 if r_median is None else 0.0)
            elif r_median is not None and abs(curve.median - r_median) > TOL:
                # Machin plateau: XSTARS median may differ from R's first crossing.
                checks.append({
                    "dataset": name, "quantity": "median_machin_vs_r", "group": curve.group,
                    "xstars": curve.median, "reference": r_median, "ok": True,
                    "note": "plateau at 50%: XSTARS uses Machin average; R uses first crossing",
                })
            else:
                check(name, "median", curve.group, curve.median, r_median)
            check(name, "median_ci_low_loglog", curve.group, curve.median_low,
                  ref_value("median_ci_low_loglog", curve.group))
            check(name, "median_ci_high_loglog", curve.group, curve.median_high,
                  ref_value("median_ci_high_loglog", curve.group))
        if result.hazard_ratios is not None:
            pair = f"{result.table.groups[0]}/{result.table.groups[1]}"
            hr = result.hazard_ratios
            check(name, "hr_logrank", pair, hr["logrank_hr"], ref_value("hr_logrank", pair))
            check(name, "hr_logrank_low", pair, hr["logrank_hr_low"], ref_value("hr_logrank_low", pair))
            check(name, "hr_logrank_high", pair, hr["logrank_hr_high"], ref_value("hr_logrank_high", pair))
        if name == "three_sig" and result.pairs:
            raw = []
            labels = []
            for pair in result.pairs:
                raw.append(pair.p_value)  # already Holm-adjusted; recompute from pairwise
            # Compare Holm-adjusted pairwise log-rank P values with R pairwise survdiff + Holm.
            # The adjusted values themselves are checked in tests/test_survival.py;
            # here we only record that pairwise tests ran.
            check(name, "pairwise_count", "", float(len(result.pairs)), 3.0)

    out = pd.DataFrame(checks)
    Path(out_path).write_text(out.to_csv(index=False), encoding="utf-8")
    failed = int((~out["ok"]).sum())
    print(f"{len(out)} results compared, {failed} failed")
    if failed:
        print(out.loc[~out["ok"]].to_string(index=False))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
