"""Compare XSTARS's IC50 and ELISA 4PL fits with GraphPad Prism.

    uv run python validation/curves/compare_prism.py validation/curves \
        validation/curves/prism/raw validation/curves/prism_comparison.csv

prism/raw holds Prism's fits, read out of the Prism project by
validation/prism_extract.py. Checked rows must agree. Rows without a check
show what Prism was not asked to compute the XSTARS way (the asymptotic
interval where XSTARS gives the profile-likelihood one) and what XSTARS 1.5.0,
whose ELISA figures keep their fit, reports instead.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from xstars.presets.cck8 import CCK8Preset, CCK8Result
from xstars.tools.standard_curve import fit_standard_curve

# Both programs run the least squares to the minimum (XSTARS since 1.5.1;
# 1.5.0 stopped up to 1e-5 relative short of it): the estimates agree to
# 2e-8 relative, the sums of squares to 1e-14. A different model, constraint
# or interval differs by far more.
RTOL = 1e-7
SS_RTOL = 1e-12


def prism_4pl(params: dict) -> tuple[float, float, float]:
    """XSTARS's 4PL as Prism writes it: (Bottom, Top, HillSlope).

    bottom + (top - bottom) / (1 + (x/ec50)^hill) is the same curve as
    Prism's Bottom + (Top - Bottom) / (1 + (IC50/x)^HillSlope) with
    HillSlope = -hill, and also as the one with bottom and top swapped and
    HillSlope = hill. Prism's Bottom is the value at x = 0.
    """
    bottom, top, hill = params["bottom"], params["top"], params["hill"]
    return (top, bottom, hill) if hill > 0 else (bottom, top, -hill)


def prism(raw: Path, sheet: str) -> dict:
    return json.loads((raw / f"{sheet}.json").read_text(encoding="utf-8"))


def estimate(record: dict, name: str, what: str = "estimate") -> float:
    """Prism's value; NaN for one it reports as undefined."""
    value = record["parameters"][name][what]
    return float("nan") if value == "undefined" else float(value)


def ic50_rows(folder: Path, raw: Path, add) -> None:
    data = pd.read_csv(folder / "ic50.csv")
    for ds, x in data.groupby("dataset", sort=False):
        wide = x.pivot(index="well", columns="log_conc", values="viability").sort_index(axis=1)
        conc = 10.0 ** wide.columns.to_numpy(dtype=float)
        preset = CCK8Preset()
        preset.last_result = CCK8Result(viability_df=wide)
        preset._fit(wide.set_axis(conc, axis=1), list(conc), "three_pl")
        fit = preset.last_result
        params = fit.fit_params
        bottom, hill = params["bottom"], params["hill"]
        log_mid = np.log10(params["midpoint"])
        logs = wide.columns.to_numpy(dtype=float)
        predicted = bottom + (100 - bottom) / (1 + 10.0 ** ((logs - log_mid) * hill))
        ss = float(((wide.to_numpy() - predicted) ** 2).sum())

        rel = prism(raw, f"{ds} relative")
        add(ds, "relative", "Bottom", bottom, estimate(rel, "Bottom"))
        add(ds, "relative", "LogIC50 (curve midpoint)", log_mid, estimate(rel, "LogIC50"), log10=True,
            note="compared as concentrations: a log near 0 inflates a relative difference")
        add(ds, "relative", "HillSlope", -hill, estimate(rel, "HillSlope"), note="XSTARS hill = -HillSlope")
        add(ds, "relative", "sum of squares", ss, rel["goodness_of_fit"]["ss"], rtol=SS_RTOL)
        add(ds, "relative", "Relative IC50 (curve midpoint)", fit.midpoint, estimate(rel, "IC50"))
        for end, i in (("lower", 0), ("upper", 1)):
            add(ds, "relative", f"Relative IC50 95% CI {end}", fit.midpoint_95ci[i],
                estimate(rel, "IC50", f"ci_{end}"), check=False,
                note="this Prism fit used the asymptotic interval; XSTARS gives the profile-likelihood one")

        ab = prism(raw, f"{ds} absolute")
        add(ds, "absolute", "IC50 (50 % crossing)", fit.ic50, estimate(ab, "AbsoluteIC50"))
        for end, i in (("lower", 0), ("upper", 1)):
            add(ds, "absolute", f"IC50 95% CI {end}", fit.ic50_95ci[i],
                estimate(ab, "AbsoluteIC50", f"ci_{end}"), check=False,
                note="this Prism fit used the asymptotic interval; XSTARS gives the profile-likelihood one")
        add(ds, "absolute", "Bottom", bottom, estimate(ab, "Bottom"))
        add(ds, "absolute", "sum of squares", ss, ab["goodness_of_fit"]["ss"], rtol=SS_RTOL)

        # Prism's default interval is the profile-likelihood one, as XSTARS's
        for kind, name, value, interval in (
            ("absolute", "AbsoluteIC50", fit.ic50, fit.ic50_95ci),
            ("relative", "IC50", fit.midpoint, fit.midpoint_95ci),
        ):
            if not (raw / f"{ds} {kind} default CI.json").exists():
                continue
            default = prism(raw, f"{ds} {kind} default CI")
            assert default["settings"]["ci_method"] == "PROFILE_LIKELIHOOD"
            label = f"{kind}, Prism's default CI"
            add(ds, label, "IC50", value, estimate(default, name))
            for end, i in (("lower", 0), ("upper", 1)):
                add(ds, label, f"IC50 95% CI {end}", interval[i], estimate(default, name, f"ci_{end}"))


def elisa_rows(folder: Path, raw: Path, add) -> None:
    data = pd.read_csv(folder / "elisa.csv")
    for ds, x in data.groupby("dataset", sort=False):
        standards = x[x.kind == "standard"]
        samples = x[x.kind != "standard"]
        conc = standards.conc.to_numpy(dtype=float)
        od = standards.od.to_numpy(dtype=float)
        theirs = prism(raw, f"{ds} 4PL")
        interpolated = {row["sample"]: row["x"] for row in theirs["interpolated"]}

        same = fit_standard_curve(conc, od, "four_pl")  # every standard, as Prism fits them
        # XSTARS 1.5.0 left the 0 standard out; its figures still do
        released = fit_standard_curve(conc, od, "four_pl", zero_standards=False)

        for label, fit, check in (("every standard", same, True), ("XSTARS 1.5.0 (0 standard left out)", released, False)):
            note = "" if check else "XSTARS 1.5.0 fits without the 0 standard; Prism with it"
            bottom, top, slope = prism_4pl(fit.params)
            add(ds, label, "Bottom", bottom, estimate(theirs, "Bottom"), check=check, note=note)
            add(ds, label, "Top", top, estimate(theirs, "Top"), check=check, note=note)
            add(ds, label, "EC50", fit.params["ec50"], estimate(theirs, "IC50"), check=check, note=note)
            add(ds, label, "HillSlope", slope, estimate(theirs, "HillSlope"), check=check, note=note)
            if check:
                predicted = fit.predict(conc)
                ss = float(((od - predicted) ** 2).sum())
                add(ds, label, "sum of squares", ss, theirs["goodness_of_fit"]["ss"], rtol=SS_RTOL)
            for _, row in samples.iterrows():
                mine = float(fit.inverse(np.array([row.od]))[0])
                add(ds, label, f"{row.kind} concentration", mine, interpolated[row.kind], check=check, note=note)


def main() -> None:
    folder, raw = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []

    def add(ds, fit, quantity, mine, theirs, rtol=RTOL, check=True, note="", log10=False):
        mine = float("nan") if mine is None else mine
        if np.isnan(mine) or np.isnan(theirs):
            # an interval end the data do not determine: both must say so
            ok = bool(np.isnan(mine) and np.isnan(theirs))
            diff = 0.0 if ok else np.inf
        else:
            if log10:
                diff = abs(10.0 ** (mine - theirs) - 1.0)
            else:
                diff = abs(mine - theirs) / abs(theirs) if theirs else abs(mine - theirs)
            ok = diff <= rtol
        rows.append((ds, fit, quantity, mine, theirs, diff, ok if check else None, note))

    ic50_rows(folder, raw, add)
    elisa_rows(folder, raw, add)
    out = pd.DataFrame(rows, columns=["dataset", "fit", "quantity", "xstars", "prism", "rel_diff", "ok", "note"])
    out.to_csv(sys.argv[3], index=False)
    checked = out[out.ok.notna()]
    print(checked.groupby(["fit", "quantity"], sort=False).agg(
        n=("ok", "size"), all_ok=("ok", "all"), max_rel_diff=("rel_diff", "max")).to_string())
    bad = checked[~checked.ok.astype(bool)]
    print("TOTAL", len(checked), "checks,", len(bad), "failed;", int(out.ok.isna().sum()), "shown without a check")
    if len(bad):
        print(bad.to_string())
    shown = out[out.ok.isna()]
    with pd.option_context("display.width", 200, "display.max_colwidth", 40):
        print(shown[["dataset", "fit", "quantity", "xstars", "prism", "rel_diff"]].to_string())
    if len(bad):
        sys.exit(1)


if __name__ == "__main__":
    main()
