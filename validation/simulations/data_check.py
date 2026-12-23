"""Data Check: warnings on clean tables, and how many planted copies it finds.

Tables have 2 to 6 groups of 3 to 6 values. Three kinds of data: fold changes
around 1, optical densities of 0.2 to 2, percentages of 20 to 100, each with
one to three decimals. A copy is planted by overwriting the last group from the
first, then rounding as the rest of the table.

    PYTHONPATH=. python validation/simulations/data_check.py validation/simulations/data_check.csv
"""
import sys

import numpy as np
import pandas as pd

from xstars.integrity import WARNING, check_groups

N = int(sys.argv[2]) if len(sys.argv) > 2 else 5_000
DATA = {"fold change": (0.5, 2.0), "optical density": (0.2, 2.0), "percent": (20.0, 100.0)}


def clean(rng, low, high):
    means = rng.uniform(low, high, rng.integers(2, 7))
    return rng.normal(means, 0.15 * means, (rng.integers(3, 7), means.size))


def plant(rng, table, kind):
    a = table[:, 0]
    if kind == "identical":
        b = a
    elif kind == "reordered":
        b = np.roll(a, rng.integers(1, a.size))
    elif kind == "constant added":
        b = a + rng.uniform(0.1, 0.5) * a.mean()
    elif kind == "times a constant":
        b = a * rng.uniform(1.2, 2.0)
    elif kind == "times a constant, each value 2 % off":
        b = a * rng.uniform(1.2, 2.0) * rng.normal(1, 0.02, a.size)
    else:
        assert kind == "three values copied"
        b = np.concatenate([a[:3], table[3:, -1]])
    return np.column_stack([table[:, :-1], b])


KINDS = ["none", "identical", "reordered", "constant added", "times a constant",
         "times a constant, each value 2 % off", "three values copied"]
rows = []
for d, (data, (low, high)) in enumerate(DATA.items()):
    for decimals in (3, 2, 1):
        for i, kind in enumerate(KINDS):
            rng = np.random.default_rng([20261223, d, decimals, i])
            hits = 0
            for _ in range(N):
                table = np.round(clean(rng, low, high), decimals)
                if kind != "none":
                    table = np.round(plant(rng, table, kind), decimals)
                names = [f"g{j}" for j in range(table.shape[1])]
                found = [f for f in check_groups(dict(zip(names, table.T))) if f.level == WARNING]
                hits += bool(found) if kind == "none" else any(set(f.groups) == {names[0], names[-1]} for f in found)
            rows.append((data, decimals, kind, round(100 * hits / N, 2)))

out = pd.DataFrame(rows, columns=["data", "decimals", "planted", "warned_percent"])
out.to_csv(sys.argv[1], index=False)
print(out.pivot(index=["data", "decimals"], columns="planted", values="warned_percent")[KINDS].to_string())
