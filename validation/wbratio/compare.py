"""Compare XSTARS's WB analysis with one experiment per row with the R reference.

XSTARS gets the raw bands as a labeled table (target rows, then the loading
control), exactly as a user selects it in Excel, with Paired on. Both
normalizations (each row's own control, the mean of the controls) are run:
their P values must both match R.
"""
import sys

import pandas as pd

from xstars import api
from xstars.config import StatsMethod, WBNormalize

data = pd.read_csv(sys.argv[1])
ref = pd.read_csv(sys.argv[2], keep_default_na=False)
rows = []
skipped = []
TOL = {"rm_gge": 1e-10}


def check(ds, normalize, test, a, b, mine):
    sel = ref[(ref.dataset == ds) & (ref.test == test) & (ref.a == a) & (ref.b == b)]
    assert len(sel) == 1, (ds, test, a, b, len(sel))
    if sel.value.iloc[0] in ("", "NA"):
        # R's car gives no Geisser-Greenhouse correction when there are
        # fewer membranes than groups; Prism does
        skipped.append((ds, normalize.value, test))
        return
    r = float(sel.value.iloc[0])
    diff = abs(mine - r)
    rows.append((ds, normalize.value, test, f"{a} vs {b}".strip(" vs"), mine, r, diff,
                 diff <= TOL.get(test, 1e-9) * max(1.0, abs(r))))


def table(x: pd.DataFrame) -> list[list[object]]:
    groups = list(dict.fromkeys(x.group))
    wide = {col: x.pivot(index="membrane", columns="group", values=col)[groups]
            for col in ("target", "reference")}
    return ([["Label", *groups]]
            + [["Target", *r] for r in wide["target"].to_numpy().tolist()]
            + [["GAPDH", *r] for r in wide["reference"].to_numpy().tolist()])


for ds, x in data.groupby("dataset", sort=False):
    groups = list(dict.fromkeys(x.group))
    control = groups[0]
    for normalize in WBNormalize:
        settings = dict(preset_wb_matched=True, preset_control_group=control, preset_wb_normalize=normalize,
                        plot=False)
        s = api.analyze(table(x), "wb", **settings).analyses[0].stats
        assert s.log_ratios
        if len(groups) == 2:
            pair = s.pairs[0]
            assert s.method == "Ratio paired t-test"
            check(ds, normalize, "ratio_t", control, groups[1], abs(pair.statistic))
            check(ds, normalize, "ratio_t_p", control, groups[1], pair.p_value)
            w = api.analyze(table(x), "wb", stats_method=StatsMethod.NONPARAMETRIC, **settings)
            check(ds, normalize, "wilcoxon_log_p", control, groups[1], w.analyses[0].stats.pairs[0].p_value)
        else:
            check(ds, normalize, "rm_F", "", "", s.omnibus_statistic)
            check(ds, normalize, "rm_gge", "", "", s.sphericity_epsilon)
            check(ds, normalize, "rm_p_gg", "", "", s.omnibus_p)
            for pair in s.pairs:
                check(ds, normalize, "ratio_holm_ctrl", pair.group_a, pair.group_b, pair.p_value)
            f = api.analyze(table(x), "wb", stats_method=StatsMethod.NONPARAMETRIC, **settings)
            check(ds, normalize, "friedman_Q", "", "", f.analyses[0].stats.omnibus_statistic)

out = pd.DataFrame(rows, columns=["dataset", "normalize", "test", "comparison", "xstars", "r", "abs_diff", "ok"])
if len(sys.argv) > 3:
    out.to_csv(sys.argv[3], index=False)
print(f"{int(out.ok.sum())}/{len(out)} agree; largest difference {out.abs_diff.max():.2e}; "
      f"{len(skipped)} not given by R: {sorted(set(skipped))}")
sys.exit(0 if out.ok.all() else 1)
