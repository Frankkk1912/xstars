"""Write the two-factor validation data sets (long format) for R.

Each data set is a table as XSTARS reads it: a label column (the row
factor) and one column per level of the column factor. The first column
level is the control of the Dunnett comparisons.
"""
import sys

import numpy as np
import pandas as pd

out = sys.argv[1]
rng = np.random.default_rng(20261220)
rows = []


def add(name, row_levels, column_levels, sizes, means, sd=1.0, digits=None):
    """*sizes* and *means* are [row][column]; a number means the same everywhere."""
    for i, row in enumerate(row_levels):
        for j, column in enumerate(column_levels):
            n = sizes if np.isscalar(sizes) else sizes[i][j]
            spread = sd if np.isscalar(sd) else sd[i][j]
            values = rng.normal(means[i][j], spread, n)
            if digits is not None:
                values = np.round(values, digits)
            for rep, value in enumerate(values, start=1):
                rows.append((name, row, column, rep, float(value)))


# Balanced designs: Type I, II and III agree.
add("b1", ["WT", "KO"], ["Vehicle", "Drug"], 5, [[10, 12], [10.5, 15]])
add("b2", ["0 h", "6 h", "24 h"], ["Control", "Low", "Mid", "High"], 4,
    [[5, 5.2, 5.1, 5.3], [5, 6, 7, 8], [5, 7, 9, 12]], sd=0.9)
# Six clusters of four treatments, three replicates: the layout of the
# figure the feature was asked for.
add("b3", ["1st Rhizo", "1st Bulk", "2nd Rhizo", "2nd Bulk", "3rd Rhizo", "3rd Bulk"],
    ["CK", "T1", "T2", "T3"], 3,
    [[20, 24, 27, 22], [15, 16, 18, 15.5], [30, 36, 41, 33],
     [22, 23, 26, 22.5], [26, 31, 30, 34], [18, 19, 21, 18]], sd=1.4)
# Unbalanced designs: only Type III matches Prism and SPSS.
add("u1", ["Male", "Female"], ["Sham", "Dose 1", "Dose 2"],
    [[5, 4, 6], [3, 6, 4]], [[8, 9, 11], [8.5, 11, 15]], sd=1.2)
add("u2", ["Young", "Adult", "Old"], ["Ctrl", "A", "B"],
    [[4, 5, 3], [6, 4, 5], [3, 3, 6]],
    [[50, 60, 70], [55, 58, 52], [70, 52, 48]], sd=5.0)
add("u3", ["Line 1", "Line 2", "Line 3", "Line 4"], ["Untreated", "Treated"],
    [[2, 7], [5, 3], [4, 4], [8, 2]],
    [[1.0, 1.6], [1.1, 2.4], [0.9, 1.0], [1.2, 3.1]],
    sd=[[0.1, 0.5], [0.2, 0.6], [0.1, 0.2], [0.2, 0.9]])
# No effect at all, and whole numbers with ties.
add("n1", ["R1", "R2", "R3"], ["C1", "C2", "C3"], [[3, 4, 3], [4, 3, 5], [3, 3, 4]],
    [[10] * 3] * 3, sd=2.0)
add("s1", ["Day 1", "Day 7"], ["Saline", "Drug A", "Drug B", "Drug C"],
    [[6, 5, 6, 4], [5, 6, 4, 6]], [[3, 4, 5, 4], [3, 6, 8, 5]], sd=1.3, digits=0)

frame = pd.DataFrame(rows, columns=["dataset", "row", "column", "rep", "value"])
frame.to_csv(out, index=False, lineterminator="\n")
