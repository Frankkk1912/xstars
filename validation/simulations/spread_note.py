"""How often XSTARS notes a small group with a large spread, and what heeding it does.

From 1.8.1 an equal-SD test comes with a note when groups differ in size and a
smaller group varies much more than the others (``unequal_spread_caution``).
``noted`` is how often that happens; the other columns are the chance of at
least one significant comparison with the equal-SD test, with Welch's (Tukey or
Games-Howell, Dunnett or Dunnett T3), and with Welch's only where noted.

    PYTHONPATH=. python validation/simulations/spread_note.py validation/simulations/spread_note.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import rules

from xstars.stats_engine import SPREAD_RATIO, unequal_spread_caution

N = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
CHECKED = 300  # tables per setting compared with the function XSTARS runs

# Group sizes; the first number is the group whose SD is changed
DESIGNS = [(3, 6), (4, 8), (5, 8), (3, 5, 5), (3, 6, 6), (5, 10, 10), (4, 6, 6, 6), (3, 6, 6, 6), (3, 3, 3)]


def noted(groups, control):
    """unequal_spread_caution on many tables at once."""
    _, v, n = rules._moments(groups)
    if n.min() == n.max():
        return np.zeros(len(v), bool)
    pooled = (v * (n - 1)).sum(axis=1) / (n - 1).sum()
    e = v / n
    compared = rules.pairs(len(n), control)
    ratio = np.stack([(e[:, a] + e[:, b]) / (pooled * (1 / n[a] + 1 / n[b])) for a, b in compared], axis=1)
    worst = ratio.argmax(axis=1)
    a, b = np.array(compared)[worst].T
    row = np.arange(len(v))
    widest = np.where(e[row, a] > e[row, b], a, b)
    return (ratio.max(axis=1) >= SPREAD_RATIO) & (n[widest] < n.max())


def run(case):
    d, sd, shift, control = case
    sizes = DESIGNS[d]
    rng = np.random.default_rng([20261224, d, int(sd), int(shift), control])
    groups = [rng.normal(0, sd if i == 0 else 1, (N, n)) for i, n in enumerate(sizes)]
    groups[0] = groups[0] + shift
    if len(sizes) == 2:
        equal, welch = rules.student(*groups), rules.welch(*groups)
    else:
        equal, welch = rules.pooled(groups, control).any(axis=1), rules.unpooled(groups, control).any(axis=1)
    note = noted(groups, control)
    names = [f"G{i}" for i in range(len(sizes))]
    for t in range(CHECKED):
        told = bool(unequal_spread_caution(names, [g[t] for g in groups], "G0" if control else None))
        assert told == note[t], (sizes, sd, t)
    return (" / ".join(map(str, sizes)), int(sd), "2 SD" if shift else "none",
            "vs first" if control else "all pairs",
            *(round(100 * x.mean(), 2) for x in (note, equal, welch, np.where(note, welch, equal))))


CASES = [(d, sd, shift, control) for d, sizes in enumerate(DESIGNS) for sd in (1.0, 2.0, 3.0)
         for shift in (0.0, 2.0) for control in ((False,) if len(sizes) == 2 else (False, True))]

if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(run, CASES))
    out = pd.DataFrame(rows, columns=["n", "sd_of_first", "difference", "comparisons", "noted_percent",
                                      "equal_sd_percent", "welch_percent", "heeded_percent"])
    out.to_csv(sys.argv[1], index=False)
    print(f"{len(out)} results, {N} tables each; {CHECKED * len(out)} notes compared with XSTARS, all the same")
