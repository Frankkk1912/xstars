"""Western blot repeats: independent samples or one experiment per row.

Each row is one experiment. The log of target / loading control is

    group effect + experiment effect (SD ``between``) + lane noise (SD ``lane``)

The experiment effect is what every lane of one membrane shares and the
loading control does not remove: exposure, antibody, transfer of the target.
With ``between`` = 0 the rows have nothing in common.

- ``independent``    XSTARS's default: ratio over the mean of the controls, then
                     the t-test, or ANOVA's Dunnett comparisons
- ``matched``        One experiment per row: log ratios, ratio paired t-test,
                     Holm over the comparisons with the control
- ``control_is_1``   each row over its own control, then the *unpaired* t-test or
                     Dunnett: a common habit, not offered by XSTARS
- ``paired_linear``  the paired t-test on ratios over the mean of the controls,
                     without logs (Holm)

    PYTHONPATH=. python validation/simulations/wb.py validation/simulations/wb.csv
"""
import sys
import warnings

import numpy as np
import pandas as pd
import rules

N = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
LANE = 0.25
warnings.filterwarnings("ignore", "Precision loss")  # control_is_1: the control has no spread, on purpose
rows = []

for k in (2, 4):
    for n in (3, 4, 5, 6):
        for between in (0.0, 0.25, 0.5, 1.0):
            for fold in (1.0, 2.0):
                rng = np.random.default_rng([20261223, k, n, int(100 * between), int(fold)])
                log = rng.normal(0, between, (N, n, 1)) + rng.normal(0, LANE, (N, n, k))
                log[:, :, -1] += np.log(fold)
                ratio = np.exp(log)
                own = ratio / ratio[:, :, :1]
                columns = [ratio[:, :, j] for j in range(k)]
                own_columns = [own[:, :, j] for j in range(k)]
                if k == 2:
                    found = {"independent": rules.student(*columns)[:, None],
                             "matched": rules.paired_t(log[:, :, 0], log[:, :, 1])[:, None],
                             "control_is_1": rules.student(*own_columns)[:, None],
                             "paired_linear": rules.paired_t(*columns)[:, None]}
                else:
                    found = {"independent": rules.pooled(columns, True), "matched": rules.paired_holm(log),
                             "control_is_1": rules.pooled(own_columns, True), "paired_linear": rules.paired_holm(ratio)}
                for rule, hits in found.items():
                    rows.append((k, n, between, LANE, fold, rule, round(100 * hits.any(axis=1).mean(), 2),
                                 round(100 * hits[:, -1].mean(), 2)))

out = pd.DataFrame(rows, columns=["groups", "experiments", "between", "lane", "fold", "rule", "any_percent", "last_percent"])
out.to_csv(sys.argv[1], index=False)
print(f"{len(out)} results, {N} tables each")
