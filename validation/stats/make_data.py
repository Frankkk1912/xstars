"""Write validation datasets (long format) for the R comparison."""
import sys
import numpy as np
import pandas as pd

out = sys.argv[1]
rng = np.random.default_rng(20261202)
rows = []
def add(name, groups, paired=False, probe=False):
    # probe: only there to find where Prism stops computing an exact P;
    # compared with Prism only, not with R
    for g, vals in groups.items():
        for i, v in enumerate(vals):
            rows.append((name, g, i + 1, float(v), paired, probe))

add("d1", {"Control": rng.normal(10, 1, 6), "Low": rng.normal(11, 1.5, 6), "High": rng.normal(13, 3, 6)})
add("d2", {"Vehicle": rng.normal(5, 0.6, 5), "A": rng.normal(5.8, 1.2, 6), "B": rng.normal(6.5, 2.0, 7), "C": rng.normal(7.5, 0.9, 8)})
add("d3", {"NC": np.round(rng.normal(20, 3, 5)), "G1": np.round(rng.normal(22, 3, 6)), "G2": np.round(rng.normal(25, 4, 4)),
           "G3": np.round(rng.normal(21, 2, 6)), "G4": np.round(rng.normal(28, 5, 5))})
subj = rng.normal(0, 2, 7)
add("p1", {"Control": 10 + subj + rng.normal(0, .8, 7), "T1": 11 + subj + rng.normal(0, .8, 7),
           "T2": 12 + 1.4 * subj + rng.normal(0, 1.5, 7), "T3": 11.5 + subj + rng.normal(0, .5, 7)}, paired=True)
subj = rng.normal(0, 1, 6)
add("p2", {"Control": 3 + subj + rng.normal(0, .4, 6), "A": 3.6 + subj + rng.normal(0, .4, 6), "B": 4.1 + subj + rng.normal(0, .9, 6)}, paired=True)

# Added for the second Prism comparison: two-group tests, exact P values of
# the rank tests (with and without ties) and the size where Prism stops
# computing an exact Kruskal-Wallis P. A separate random stream, so the data
# sets above stay the same.
rng = np.random.default_rng(20261205)
add("t1", {"Control": rng.normal(10, 1.0, 5), "Treated": rng.normal(12, 1.8, 6)})
add("t2", {"Control": np.round(rng.normal(5, 1, 6)), "Treated": np.round(rng.normal(6.5, 1, 6))})
add("t3", {"Control": rng.normal(20, 4, 12), "Treated": rng.normal(23, 4, 15)})
add("t4", {"Control": rng.normal(8, 0.5, 4), "Treated": rng.normal(9.5, 2.0, 8)})
subj = rng.normal(0, 1.5, 8)
add("w1", {"Before": 6 + subj + rng.normal(0, .5, 8), "After": 7 + subj + rng.normal(0, .8, 8)}, paired=True)
subj = np.round(rng.normal(10, 2, 10))
add("w2", {"Before": subj, "After": subj + np.round(rng.normal(1, 1.5, 10))}, paired=True)
add("k1", {g: rng.normal(m, 1, 7) for g, m in (("Control", 0), ("A", 0.8), ("B", 1.2))})
add("k2", {g: rng.normal(m, 1, n) for g, m, n in (("Control", 0, 7), ("A", 0.8, 7), ("B", 1.2, 8))})
add("k3", {g: rng.normal(m, 1, 4) for g, m in (("Control", 0), ("A", 0.6), ("B", 1.2), ("C", 1.6))})
add("k4", {g: rng.normal(m, 1, 5) for g, m in (("Control", 0), ("A", 0.6), ("B", 1.2), ("C", 1.6))})
add("k5", {g: np.round(rng.normal(m, 1, n)) for g, m, n in (("Control", 3, 5), ("A", 4, 5), ("B", 5, 6))})
subj = rng.normal(0, 1, 8)
add("f1", {g: np.round(4 + m + subj + rng.normal(0, .6, 8)) for g, m in (("Control", 0), ("A", .5), ("B", 1))}, paired=True)
subj = rng.normal(0, 1, 6)
add("f2", {g: 4 + m + subj + rng.normal(0, .5, 6) for g, m in (("Control", 0), ("A", .4), ("B", .8), ("C", 1.2))}, paired=True)

# Where Prism stops computing an exact Kruskal-Wallis P: k2 (1.1e9 ways to
# split the values into groups of these sizes) was exact, k4 (1.2e10) was not.
# These sizes fall between, with 3 and 4 groups. Own random stream again.
rng = np.random.default_rng(20261207)
for name, sizes in (("k6", (6, 7, 10)), ("k7", (7, 8, 8)), ("k8", (6, 7, 11)), ("k9", (4, 10, 11)),
                    ("k10", (6, 8, 10)), ("k11", (8, 8, 8)), ("k12", (4, 11, 11)), ("k13", (4, 4, 5, 5)),
                    ("k14", (2, 5, 5, 8)), ("k15", (4, 4, 4, 8)),
                    # second batch: many values but few arrangements, and between 1.1e9 and 2e9
                    ("k16", (3, 10, 11)), ("k17", (2, 3, 7, 8)), ("k18", (6, 6, 11)), ("k19", (5, 8, 10)),
                    ("k20", (5, 9, 9))):
    add(name, {g: rng.normal(0.4 * i, 1, n) for i, (g, n) in enumerate(zip(("Control", "A", "B", "C"), sizes))},
        probe=True)

# Third batch. k16 (24 values, 7.1e8 arrangements) and every 23-value set were
# approximate, so the number of values matters as well: few arrangements with
# 22 or 23 values, 3 to 5 groups, and 4 groups between 1.1e9 and 2.1e9
# arrangements. f3-f6: the same question for Friedman (f2, 24^6 = 1.9e8
# orderings, was exact; p1, 24^7 = 4.6e9, was not).
rng = np.random.default_rng(20261208)
names = ("Control", "A", "B", "C", "D")
for name, sizes in (("k21", (2, 2, 19)), ("k22", (1, 2, 9, 10)), ("k23", (2, 2, 2, 17)), ("k24", (2, 2, 2, 2, 12)),
                    ("k25", (1, 1, 2, 2, 16)), ("k26", (2, 4, 5, 9)), ("k27", (1, 3, 8, 10)), ("k28", (1, 5, 6, 9)),
                    ("k29", (2, 4, 6, 8)), ("k30", (2, 4, 7, 7))):
    add(name, {g: rng.normal(0.4 * i, 1, n) for i, (g, n) in enumerate(zip(names, sizes))}, probe=True)
for name, (n, k) in (("f3", (10, 3)), ("f4", (11, 3)), ("f5", (12, 3)), ("f6", (4, 5))):
    subj = rng.normal(0, 1, n)
    add(name, {g: 4 + 0.3 * i + subj + rng.normal(0, .6, n) for i, g in enumerate(names[:k])}, paired=True,
        probe=True)

# Fourth batch: k30 (1,995,364,800 arrangements) was exact and k14
# (2,095,133,040) was not. These two have just over 2e9; f7 has 8! ** 2 = 1.6e9
# orderings.
rng = np.random.default_rng(20261209)
names = ("Control", "A", "B", "C", "D", "E", "F", "G")
for name, sizes in (("k31", (2, 4, 4, 12)), ("k32", (1, 2, 3, 3, 3, 4))):
    add(name, {g: rng.normal(0.4 * i, 1, n) for i, (g, n) in enumerate(zip(names, sizes))}, probe=True)
subj = rng.normal(0, 1, 2)
add("f7", {g: 4 + 0.3 * i + subj + rng.normal(0, .6, 2) for i, g in enumerate(names)}, paired=True, probe=True)
pd.DataFrame(rows, columns=["dataset", "group", "subject", "value", "paired", "exact_limit_probe"]).to_csv(out, index=False)
