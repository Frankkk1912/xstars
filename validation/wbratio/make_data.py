"""Write WB data sets for the ratio-test validation (long format).

Each row of a data set is one membrane (one experiment): a target band and
a loading-control band per group. Membranes differ in transfer and
exposure, which multiplies every band on them, as on real blots.
"""
import sys

import numpy as np
import pandas as pd

out = sys.argv[1]
rng = np.random.default_rng(20261221)
rows = []


def add(name, folds, membranes, spread=0.25, membrane_spread=0.5):
    """*folds*: the true fold change of each group (control first)."""
    gain = np.exp(rng.normal(0, membrane_spread, membranes))  # transfer, exposure
    for m in range(membranes):
        for group, fold in folds.items():
            reference = 20000 * gain[m] * np.exp(rng.normal(0, 0.08))
            target = 8000 * fold * gain[m] * np.exp(rng.normal(0, spread))
            rows.append((name, m + 1, group, round(target, 1), round(reference, 1)))


add("r1", {"Con": 1, "siRNA": 0.55}, 3)
add("r2", {"Con": 1, "OE": 1.8}, 4, spread=0.35)
add("r3", {"Con": 1, "Drug": 0.9}, 6, spread=0.15)
add("r4", {"Con": 1, "A": 1.6, "B": 0.6}, 3)
add("r5", {"Con": 1, "1h": 1.3, "3h": 2.1, "6h": 1.5}, 4)
add("r6", {"Con": 1, "Ad": 0.5, "DOX": 0.7, "Ad+DOX": 0.3}, 3, spread=0.3)
add("r7", {"Ctrl": 1, "a": 1.2, "b": 1.1, "c": 0.8, "d": 1.9}, 5, spread=0.2, membrane_spread=0.8)
add("r8", {"Con": 1, "Low": 1.0, "High": 1.0}, 6)  # no real difference
pd.DataFrame(rows, columns=["dataset", "membrane", "group", "target", "reference"]).to_csv(out, index=False)
