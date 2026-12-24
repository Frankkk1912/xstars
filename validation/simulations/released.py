"""Rerun the simulation results quoted in the README and the release notes.

The first simulations (1.5.0, 1.5.1) were run without keeping the script, and
the notes do not give every setting. ``setting`` is what was used here;
settings the notes leave open are marked in README.md.

    PYTHONPATH=. python validation/simulations/released.py validation/simulations/released.csv
"""
import sys

import numpy as np
import pandas as pd
import rules

N = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
rows = []


def normal(rng, means, sds, sizes):
    return [rng.normal(m, s, (N, n)) for m, s, n in zip(means, sds, sizes)]


def add(source, what, setting, quoted, hits):
    rate = 100 * float(np.mean(hits))
    rows.append((source, what, setting, quoted, round(rate, 2), round(100 * np.sqrt(rate / 100 * (1 - rate / 100) / N), 2)))


# 1.5.0: what choosing the test from the data did in 1.4
rng = np.random.default_rng(150)
for n, quoted in ((5, 18), (6, 21)):
    g = normal(rng, [0] * 4, [1] * 4, [n] * 4)
    add("1.5.0", "switched to Kruskal-Wallis", f"4 groups, n = {n}, equal SD, no difference", quoted,
        ~(rules.looks_normal(g) & rules.looks_equal(g)))
for ratio, label in ((2, "variance ratio 4 (SD ratio 2)"), (4, "SD ratio 4")):
    a, b = normal(rng, [0, 0], [1, ratio], [3, 3])
    # 1.4 did not run Shapiro-Wilk below 5 values, so only the variance test chose
    old = np.where(rules.looks_equal([a, b]), rules.student(a, b), rules.welch(a, b))
    add("1.5.0", "false positives, 1.4 Auto", f"2 groups, n = 3, {label}, no difference", 9.1, old)
    add("1.5.0", "false positives, Welch's t-test", f"2 groups, n = 3, {label}, no difference", 6.3, rules.welch(a, b))

# 1.5.1: power of the equal-SD and the Welch tests
rng = np.random.default_rng(151)
quoted = {3: (36, 21), 4: (54, 41), 6: (80, 73)}
for n, (tukey, games_howell) in quoted.items():
    g = normal(rng, [0, 1, 2], [1] * 3, [n] * 3)
    last = rules.pairs(3, control=False).index((0, 2))
    t, gh = rules.pooled(g, False), rules.unpooled(g, False)
    setting = f"3 groups, n = {n}, equal SD, means 0, 1, 2 SD"
    add("1.5.1, README" if n == 3 else "1.5.1", "Tukey finds the 2 SD difference", setting, tukey, t[:, last])
    add("1.5.1, README" if n == 3 else "1.5.1", "Games-Howell finds the 2 SD difference", setting, games_howell, gh[:, last])
    if n == 3:
        add("1.5.1", "one-way ANOVA significant", setting, 39, rules.anova(g))
        add("1.5.1", "Welch's ANOVA significant", setting, 27, rules.welch_anova(g))
        add("", "Tukey finds a 1 SD difference (0 and 1)", setting, None, t[:, 0])
        add("", "Games-Howell finds a 1 SD difference (0 and 1)", setting, None, gh[:, 0])

# 1.5.1: the price of assuming equal SDs
g = normal(rng, [0] * 3, [1, 1, 3], [3] * 3)
add("1.5.1", "Tukey, any false positive", "3 groups, n = 3, one SD three times the others", 8.7, rules.pooled(g, False).any(axis=1))
g = normal(rng, [0] * 3, [3, 1, 1], [3, 6, 6])
add("1.5.1", "one-way ANOVA, false positives", "3 groups, n = 3, 6, 6, the group of 3 with three times the SD", 20, rules.anova(g))

out = pd.DataFrame(rows, columns=["source", "result", "setting", "quoted_percent", "rerun_percent", "standard_error"])
out.to_csv(sys.argv[1], index=False)
print(out.to_string(index=False))
