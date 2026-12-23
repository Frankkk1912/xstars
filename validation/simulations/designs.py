"""False positives and power of the test rules, over designs of a wet lab.

Four ways to test unpaired groups:

- ``equal_sd``  what Auto runs: t-test; ANOVA with Tukey or Dunnett
- ``welch``     Welch's t-test; Welch's ANOVA with Games-Howell or Dunnett T3
- ``ranks``     Mann-Whitney; Dunn's test
- ``recipe``    Shapiro-Wilk and Brown-Forsythe on the same data choose one of
                the three above

``any`` is the chance of at least one significant comparison (the familywise
error when nothing differs); ``last`` is the chance that the comparison of the
last group with the first is significant (power when it differs).

    PYTHONPATH=. python validation/simulations/designs.py validation/simulations/designs.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import rules

N = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
SHIFT = 2.0  # the true difference, in SDs of the first group
LOG_SD = 0.4  # skewed data: SD of the logs, a CV of about 42 %


def design(rng, shape, k, n, effect):
    """*effect* False: every group has the same mean."""
    sizes, sds = [n] * k, [1.0] * k
    if shape == "skewed":  # lognormal; the last group is shifted on the log scale
        return [np.exp(rng.normal(LOG_SD * SHIFT * (effect and i == k - 1), LOG_SD, (N, n))) for i in range(k)]
    if shape == "SD x2, last group":
        sds[-1] = 2.0
    elif shape == "SD x3, last group":
        sds[-1] = 3.0
    elif shape == "SD x3, last group, others twice as large":
        sds[-1], sizes = 3.0, [2 * n] * (k - 1) + [n]
    elif shape == "SD x3, last group, itself twice as large":
        sds[-1], sizes = 3.0, [n] * (k - 1) + [2 * n]
    else:
        assert shape == "equal SD"
    return [rng.normal(SHIFT * (effect and i == k - 1), sd, (N, m)) for i, (m, sd) in enumerate(zip(sizes, sds))]


SHAPES = ["equal SD", "SD x2, last group", "SD x3, last group", "SD x3, last group, others twice as large",
          "SD x3, last group, itself twice as large", "skewed"]


def run(case):
    """All rules on one setting; each setting has its own seed, so the order does not matter."""
    s, shape, k, n, effect = case
    rows = []
    rng = np.random.default_rng([20261223, s, k, n, effect])
    g = design(rng, shape, k, n, effect)
    normal, equal = rules.looks_normal(g), rules.looks_equal(g)
    for control in ((False,) if k == 2 else (False, True)):
        if k == 2:
            found = {"equal_sd": rules.student(*g)[:, None], "welch": rules.welch(*g)[:, None],
                     "ranks": rules.mann_whitney(*g)[:, None]}
        else:
            found = {"equal_sd": rules.pooled(g, control), "welch": rules.unpooled(g, control),
                     "ranks": rules.dunn(g, control)}
        found["recipe"] = rules.choose(normal, equal, found["equal_sd"], found["welch"], found["ranks"])
        last = rules.pairs(k, True if k == 2 else control).index((0, k - 1))
        for rule, hits in found.items():
            rows.append((shape, k, n, "2 SD" if effect else "none", "vs first" if control or k == 2 else "all pairs",
                         rule, round(100 * hits.any(axis=1).mean(), 2), round(100 * hits[:, last].mean(), 2)))
    return rows


CASES = [(s, shape, k, n, effect)
         for s, shape in enumerate(SHAPES) for k in (2, 3, 4, 5) for n in (3, 4, 5, 6, 8, 10) for effect in (False, True)
         if not ("twice" in shape and 2 * n > 11)]  # rules.shapiro_p covers 3 to 11 values

if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        rows = [row for part in pool.map(run, CASES) for row in part]
    out = pd.DataFrame(rows, columns=["design", "groups", "n", "difference", "comparisons", "rule", "any_percent", "last_percent"])
    out.to_csv(sys.argv[1], index=False)
    print(f"{len(out)} results, {N} tables each")
