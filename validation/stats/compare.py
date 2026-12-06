"""Compare XSTARS p-values with the R reference values."""
import sys
import numpy as np
import pandas as pd
import scikit_posthocs as sp
from xstars.config import DataType, StatsMethod as M, PostHoc as P, ComparisonMode as C
from xstars.config import PrismConfig as _PrismConfig


def PrismConfig(**kw):
    # R has no score detection: Auto runs the tests for measurements.
    return _PrismConfig(data_type=DataType.CONTINUOUS, **kw)
from xstars.stats_engine import StatsEngine, _welch_anova

data = pd.read_csv(sys.argv[1]); ref = pd.read_csv(sys.argv[2]).fillna("")
rows = []
def check(ds, test, a, b, mine, tol):
    sel = ref[(ref.dataset == ds) & (ref.test == test) & (((ref.a == a) & (ref.b == b)) | ((ref.a == b) & (ref.b == a)))]
    assert len(sel) == 1, (ds, test, a, b, len(sel))
    r = float(sel.value.iloc[0])
    rows.append((ds, test, f"{a} vs {b}".strip(" vs"), mine, r, abs(mine - r), abs(mine - r) <= tol))

def run(wide, **kw):
    return {frozenset((p.group_a, p.group_b)): p for p in StatsEngine(PrismConfig(**kw)).analyze(wide).pairs}

def only_pair(wide, **kw):
    r = StatsEngine(PrismConfig(**kw)).analyze(wide)
    assert len(r.pairs) == 1
    return r, r.pairs[0]

for ds, x in data.groupby("dataset", sort=False):
    if x.exact_limit_probe.iloc[0]:
        continue  # compared with Prism only (compare_prism.py)
    groups = list(dict.fromkeys(x.group)); ctrl = groups[0]
    wide = pd.DataFrame({g: pd.Series(x.value[x.group == g].to_numpy()) for g in groups})
    if len(groups) == 2:
        a, b = groups
        if not x.paired.iloc[0]:
            r, pr = only_pair(wide, stats_method=M.WELCH)
            assert r.method == "Welch's t-test", r.method
            check(ds, "welch_t", a, b, abs(pr.statistic), 1e-9); check(ds, "welch_p", a, b, pr.p_value, 1e-12)
            r, pr = only_pair(wide, stats_method=M.EQUAL_VARIANCE)
            check(ds, "student_t", a, b, abs(pr.statistic), 1e-9); check(ds, "student_p", a, b, pr.p_value, 1e-12)
            r, pr = only_pair(wide, stats_method=M.NONPARAMETRIC)
            assert r.p_exact, ds
            check(ds, "mann_whitney_U", a, b, pr.statistic, 1e-9); check(ds, "mann_whitney_p_exact", a, b, pr.p_value, 1e-12)
        else:
            r, pr = only_pair(wide, paired=True)
            check(ds, "paired_t", a, b, abs(pr.statistic), 1e-9); check(ds, "paired_t_p", a, b, pr.p_value, 1e-12)
            # Wilcoxon: R's statistic is the positive rank sum, XSTARS the smaller one;
            # zero differences are left out in both.
            r, pr = only_pair(wide, paired=True, stats_method=M.NONPARAMETRIC)
            assert r.p_exact, ds
            check(ds, "wilcoxon_p_exact", a, b, pr.p_value, 1e-12)
    elif not x.paired.iloc[0]:
        f, df1, df2, p = _welch_anova([wide[g].dropna().to_numpy() for g in groups])
        check(ds, "welch_anova_F", "", "", f, 1e-9); check(ds, "welch_anova_df2", "", "", df2, 1e-9); check(ds, "welch_anova_p", "", "", p, 1e-12)
        r = StatsEngine(PrismConfig(stats_method=M.WELCH, comparisons=C.ALL_PAIRS)).analyze(wide)
        assert r.method == "Welch's ANOVA + Games-Howell"
        for pr in r.pairs: check(ds, "games_howell", pr.group_a, pr.group_b, pr.p_value, 1e-6)
        r = StatsEngine(PrismConfig(stats_method=M.EQUAL_VARIANCE, comparisons=C.ALL_PAIRS)).analyze(wide)
        check(ds, "anova_p", "", "", r.omnibus_p, 1e-12)
        for pr in r.pairs: check(ds, "tukey", pr.group_a, pr.group_b, pr.p_value, 1e-6)
        for pr in run(wide, stats_method=M.EQUAL_VARIANCE).values(): check(ds, "dunnett", pr.group_a, pr.group_b, pr.p_value, 5e-6)
        for pr in run(wide, stats_method=M.EQUAL_VARIANCE, comparisons=C.ALL_PAIRS, posthoc=P.BONFERRONI).values():
            check(ds, "bonferroni_all", pr.group_a, pr.group_b, pr.p_value, 1e-9)
        for pr in run(wide, stats_method=M.EQUAL_VARIANCE, posthoc=P.HOLM_SIDAK).values():
            check(ds, "holm_sidak_ctrl", pr.group_a, pr.group_b, pr.p_value, 1e-9)
        r = StatsEngine(PrismConfig(stats_method=M.NONPARAMETRIC, comparisons=C.ALL_PAIRS)).analyze(wide)
        check(ds, "kruskal_H", "", "", r.omnibus_statistic, 1e-9)
        if not r.p_exact:  # R has the chi-square P only; exact P is checked against Prism
            check(ds, "kruskal_p", "", "", r.omnibus_p, 1e-12)
        for pr in r.pairs: check(ds, "dunn_all", pr.group_a, pr.group_b, pr.p_value, 1e-9)
        for pr in run(wide, stats_method=M.NONPARAMETRIC).values(): check(ds, "dunn_ctrl", pr.group_a, pr.group_b, pr.p_value, 1e-9)
        t3 = StatsEngine(PrismConfig(stats_method=M.WELCH)).analyze(wide)
        assert t3.method == "Welch's ANOVA + Dunnett T3" and t3.control_group == ctrl, (t3.method, t3.control_group)
        for pr in t3.pairs:
            check(ds, "t3_t", pr.group_a, pr.group_b, pr.statistic, 1e-9)
            check(ds, "smm_rounded_df", pr.group_a, pr.group_b, pr.p_value, 5e-6)
    else:
        r = StatsEngine(PrismConfig(paired=True, comparisons=C.ALL_PAIRS)).analyze(wide)
        check(ds, "rm_F", "", "", r.omnibus_statistic, 1e-9); check(ds, "rm_gge", "", "", r.sphericity_epsilon, 1e-9)
        check(ds, "rm_p_gg", "", "", r.omnibus_p, 1e-12)
        for pr in r.pairs: check(ds, "paired_holm_all", pr.group_a, pr.group_b, pr.p_value, 1e-9)
        for pr in run(wide, paired=True).values(): check(ds, "paired_holm_ctrl", pr.group_a, pr.group_b, pr.p_value, 1e-9)
        r = StatsEngine(PrismConfig(paired=True, stats_method=M.NONPARAMETRIC, comparisons=C.ALL_PAIRS)).analyze(wide)
        check(ds, "friedman_Q", "", "", r.omnibus_statistic, 1e-9)
        if not r.p_exact:
            check(ds, "friedman_p", "", "", r.omnibus_p, 1e-12)
        # Dunn after Friedman: scikit-posthocs Siegel-Friedman, Bonferroni
        sf = sp.posthoc_siegel_friedman(wide.to_numpy(), p_adjust="bonferroni")
        for pr in r.pairs:
            i, j = groups.index(pr.group_a), groups.index(pr.group_b)
            rows.append((ds, "dunn_friedman(sp)", f"{pr.group_a} vs {pr.group_b}", pr.p_value, float(sf.iloc[i, j]),
                         abs(pr.p_value - float(sf.iloc[i, j])),
                         abs(pr.p_value - float(sf.iloc[i, j])) <= 1e-9))

out = pd.DataFrame(rows, columns=["dataset", "test", "comparison", "xstars", "reference", "abs_diff", "ok"])
out.to_csv(sys.argv[3], index=False)
summary = out.groupby("test", sort=False).agg(n=("ok", "size"), all_ok=("ok", "all"), max_abs_diff=("abs_diff", "max"))
print(summary.to_string()); print("TOTAL", len(out), "checks,", int((~out.ok).sum()), "failed")
if (~out.ok).any(): print(out[~out.ok].to_string())
sys.exit(int((~out.ok).any()))
