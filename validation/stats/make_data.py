"""Write validation datasets (long format) for the R comparison."""
import sys
import numpy as np
import pandas as pd

out = sys.argv[1]
rng = np.random.default_rng(20261202)
rows = []
def add(name, groups, paired=False):
    for g, vals in groups.items():
        for i, v in enumerate(vals):
            rows.append((name, g, i + 1, float(v), paired))

add("d1", {"Control": rng.normal(10, 1, 6), "Low": rng.normal(11, 1.5, 6), "High": rng.normal(13, 3, 6)})
add("d2", {"Vehicle": rng.normal(5, 0.6, 5), "A": rng.normal(5.8, 1.2, 6), "B": rng.normal(6.5, 2.0, 7), "C": rng.normal(7.5, 0.9, 8)})
add("d3", {"NC": np.round(rng.normal(20, 3, 5)), "G1": np.round(rng.normal(22, 3, 6)), "G2": np.round(rng.normal(25, 4, 4)),
           "G3": np.round(rng.normal(21, 2, 6)), "G4": np.round(rng.normal(28, 5, 5))})
subj = rng.normal(0, 2, 7)
add("p1", {"Control": 10 + subj + rng.normal(0, .8, 7), "T1": 11 + subj + rng.normal(0, .8, 7),
           "T2": 12 + 1.4 * subj + rng.normal(0, 1.5, 7), "T3": 11.5 + subj + rng.normal(0, .5, 7)}, paired=True)
subj = rng.normal(0, 1, 6)
add("p2", {"Control": 3 + subj + rng.normal(0, .4, 6), "A": 3.6 + subj + rng.normal(0, .4, 6), "B": 4.1 + subj + rng.normal(0, .9, 6)}, paired=True)
pd.DataFrame(rows, columns=["dataset", "group", "subject", "value", "paired"]).to_csv(out, index=False)
