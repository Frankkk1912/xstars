"""Write the curve-fit validation data: IC50 (CCK-8) and ELISA standard curves.

    python validation/curves/make_data.py validation/curves

Writes ic50.csv (log10 concentration in µM, viability %, three wells per dose)
and elisa.csv (concentration, OD, two wells per standard; rows without a
concentration are samples to read off the curve).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
rng = np.random.default_rng(20261206)

# Viability falls from 100 % (top fixed, as XSTARS fits it) to a bottom.
log_doses = np.log10([0.03, 0.1, 0.3, 1, 3, 10, 30, 100])
rows = []
for name, bottom, log_mid, hill, noise in (
    ("c1", 5.0, np.log10(2.0), 1.2, 4.0),    # full inhibition
    ("c2", 30.0, np.log10(1.0), 1.0, 4.0),   # partial: 50 % and midpoint differ
    ("c3", 0.0, np.log10(5.0), 2.5, 6.0),    # steep, noisier
):
    curve = bottom + (100 - bottom) / (1 + 10 ** ((log_doses - log_mid) * hill))
    for well in range(3):
        for x, y in zip(log_doses, curve + rng.normal(0, noise, len(curve))):
            rows.append((name, float(x), well + 1, float(y)))
pd.DataFrame(rows, columns=["dataset", "log_conc", "well", "viability"]).to_csv(out / "ic50.csv", index=False)

# OD rises with concentration; the 0 standard is part of the curve.
rows = []
for name, conc, bottom, top, ec50, hill, noise, samples in (
    ("e1", [0, 15.6, 31.25, 62.5, 125, 250, 500, 1000], 0.05, 2.8, 250.0, 1.3, 0.03,
     [0.12, 0.35, 0.8, 1.5, 2.2, 2.55]),
    ("e2", [0, 0.156, 0.3125, 0.625, 1.25, 2.5, 5, 10], 0.08, 3.2, 3.0, 1.0, 0.04,
     [0.15, 0.4, 0.9, 1.6, 2.3]),
):
    conc = np.array(conc)
    curve = bottom + (top - bottom) / (1 + (np.divide(ec50, conc, out=np.full(len(conc), np.inf), where=conc > 0)) ** hill)
    for well in range(2):
        for x, y in zip(conc, curve + rng.normal(0, noise, len(conc))):
            rows.append((name, "standard", float(x), well + 1, float(round(y, 4))))
    for i, od in enumerate(samples, start=1):
        rows.append((name, f"S{i}", np.nan, 1, od))
pd.DataFrame(rows, columns=["dataset", "kind", "conc", "well", "od"]).to_csv(out / "elisa.csv", index=False)
print(f"wrote {out}")
