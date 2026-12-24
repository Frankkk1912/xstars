"""rules.py decides as XSTARS does: same random tables, same decisions.

Prints the number of decisions compared and exits non-zero on any difference.
"""
import sys

import numpy as np
import pandas as pd
import rules
from scipy import stats

from xstars import api
from xstars.config import ComparisonMode as C
from xstars.config import DataType, PrismConfig
from xstars.config import StatsMethod as M
from xstars.stats_engine import StatsEngine

TABLES = int(sys.argv[1]) if len(sys.argv) > 1 else 40
rng = np.random.default_rng(20261223)
compared = failed = 0


def same(what, mine, engine):
    global compared, failed
    mine, engine = np.asarray(mine), np.asarray(engine)
    assert mine.shape == engine.shape, (what, mine.shape, engine.shape)
    compared += mine.size
    if (mine != engine).any():
        failed += int((mine != engine).sum())
        print(f"{what}: {(mine != engine).sum()} of {mine.size} differ")


def engine(groups, method, control=False):
    """(overall P < 0.05, comparisons P < 0.05) from StatsEngine, per table."""
    names = [f"g{i}" for i in range(len(groups))]
    cfg = PrismConfig(stats_method=method, data_type=DataType.CONTINUOUS,
                      comparisons=C.VS_CONTROL if control else C.ALL_PAIRS,
                      control_group=names[0] if control else None)
    overall, each = [], []
    for t in range(len(groups[0])):
        r = StatsEngine(cfg).analyze(pd.DataFrame({n: pd.Series(g[t]) for n, g in zip(names, groups)}))
        overall.append(r.omnibus_p is not None and r.omnibus_p < rules.ALPHA)
        each.append([p.p_value < rules.ALPHA for p in r.pairs])
    return overall, each


for sizes, sds in (((3, 3), (1, 3)), ((5, 5), (1, 1)), ((3, 6), (3, 1)), ((8, 8), (1, 2))):
    a, b = (rng.normal(2 * i, s, (TABLES, n)) for i, (n, s) in enumerate(zip(sizes, sds)))
    for method, rule in ((M.AUTO, rules.student), (M.WELCH, rules.welch), (M.NONPARAMETRIC, rules.mann_whitney)):
        same(f"{method.value} {sizes}", rule(a, b), [x[0] for x in engine([a, b], method)[1]])

for sizes, sds in (((3, 3, 3), (1, 1, 1)), ((3, 6, 6), (3, 1, 1)), ((4,) * 4, (1, 1, 1, 3)), ((6,) * 5, (1,) * 5)):
    groups = [rng.normal(2 * (i == len(sizes) - 1), s, (TABLES, n)) for i, (n, s) in enumerate(zip(sizes, sds))]
    for control in (False, True):
        for method, overall, each in ((M.AUTO, rules.anova, rules.pooled), (M.WELCH, rules.welch_anova, rules.unpooled),
                                      (M.NONPARAMETRIC, None, rules.dunn)):
            o, e = engine(groups, method, control)
            if overall is not None:
                same(f"{method.value} overall {sizes}", overall(groups), o)
            same(f"{method.value} comparisons {sizes} control={control}", each(groups, control), e)

# One experiment per row: the WB preset on ratios, against the paired rules on logs
for k, n in ((2, 3), (2, 5), (4, 3), (4, 5)):
    x = np.exp(rng.normal(0, 0.5, (TABLES, n, 1)) + rng.normal(0, 0.2, (TABLES, n, k)) + 0.7 * (np.arange(k) == k - 1))
    names = [f"g{i}" for i in range(k)]
    results = [api.analyze([names, *table.tolist()], "wb", preset_wb_matched=True, preset_control_group="g0",
                           plot=False).analyses[0].stats for table in x]
    assert all(r.log_ratios for r in results)
    log = np.log(x)
    if k == 2:
        same(f"ratio paired t {n}", rules.paired_t(log[:, :, 0], log[:, :, 1]),
             [r.pairs[0].p_value < rules.ALPHA for r in results])
    else:
        same(f"ratio RM ANOVA {k}x{n}", rules.rm_anova(log), [r.omnibus_p < rules.ALPHA for r in results])
        same(f"ratio Holm {k}x{n}", rules.paired_holm(log),
             [[p.p_value < rules.ALPHA for p in r.pairs] for r in results])

for n in range(3, 12):
    x = np.exp(rng.normal(0, 0.8, (TABLES, n)))
    p = np.array([stats.shapiro(row).pvalue for row in x])
    same(f"Shapiro-Wilk {n}", np.isclose(rules.shapiro_p(x), p, atol=1e-5), np.full(TABLES, True))

print(f"{compared} decisions compared, {failed} failed")
sys.exit(failed > 0)
