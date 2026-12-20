"""Write the difference patterns the letters are checked on.

Each pattern lists, for groups g1..gk in order of mean (largest first),
which pairs differ significantly. Three kinds: every pattern of 3 and 4
groups, random patterns of 5 to 9 groups, and patterns from Tukey's test on
random data (the realistic ones, where close means do not differ).
"""
import itertools
import sys

import numpy as np
from scipy import stats

out = sys.argv[1]
rng = np.random.default_rng(20261220)
rows = []


def add(name, k, differ):
    text = ";".join(f"g{i + 1}-g{j + 1}" for i, j in sorted(differ))
    rows.append(f"{name},{k},{text}")


count = 0
for k in (3, 4):
    pairs = list(itertools.combinations(range(k), 2))
    for mask in itertools.product((False, True), repeat=len(pairs)):
        count += 1
        add(f"all{count}", k, [p for p, m in zip(pairs, mask) if m])
for n in range(120):
    k = int(rng.integers(5, 10))
    pairs = list(itertools.combinations(range(k), 2))
    share = rng.uniform(0.1, 0.9)
    add(f"rand{n + 1}", k, [p for p in pairs if rng.random() < share])
for n in range(120):
    k = int(rng.integers(3, 10))
    means = np.sort(rng.normal(10, 2, k))[::-1]
    data = [rng.normal(m, 1.0, int(rng.integers(3, 9))) for m in means]
    order = np.argsort([-d.mean() for d in data], kind="stable")
    data = [data[i] for i in order]
    p = stats.tukey_hsd(*data).pvalue
    add(f"tukey{n + 1}", k, [(i, j) for i, j in itertools.combinations(range(k), 2) if p[i, j] < 0.05])

with open(out, "w", encoding="utf-8", newline="\n") as handle:
    handle.write("pattern,groups,differ\n" + "\n".join(rows) + "\n")
