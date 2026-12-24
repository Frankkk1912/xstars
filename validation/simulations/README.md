# Simulations: false positives and power of the test rules

The other folders check that XSTARS computes the same numbers as R and
GraphPad Prism. This one asks what those tests do with the small groups of a
wet lab: how often they call a difference that is not there, and how often they
find one that is.

`rules.py` makes XSTARS's decisions (P < 0.05 or not) on many tables at once;
`check.py` compares it with `StatsEngine` and the WB preset on the same random
tables (8,760 decisions with 60 tables per case, all the same). Every setting
has its own fixed seed. The results below are in the CSV files.

```bash
export PYTHONPATH=.
python validation/simulations/check.py 60
python validation/simulations/released.py validation/simulations/released.csv
python validation/simulations/designs.py validation/simulations/designs.csv
python validation/simulations/spread_note.py validation/simulations/spread_note.csv
python validation/simulations/wb.py validation/simulations/wb.csv
python validation/simulations/data_check.py validation/simulations/data_check.csv
```

`released.py` uses 200,000 tables per setting, `designs.py`, `spread_note.py`
and `wb.py` 100,000 (standard error at most 0.16 percentage points), `data_check.py` 5,000.

## Numbers quoted in the README and release notes

The scripts behind the numbers in 1.5.0 and 1.5.1 were not kept and the notes
do not give every setting. The size of the true difference in 1.5.1 was worked
out from the results: three groups with means 0, 1 and 2 SD fit all of them.

| Quoted in | Result | Quoted | Rerun |
| --- | --- | --- | --- |
| README, 1.5.1 | Tukey / Games-Howell find a 2 SD difference, n = 3 | 36 % / 21 % | 36.0 % / 20.9 % |
| 1.5.1 | the same, n = 4 | 54 % / 41 % | 54.1 % / 41.0 % |
| 1.5.1 | the same, n = 6 | 80 % / 73 % | 79.6 % / 73.0 % |
| 1.5.1 | one-way / Welch's ANOVA, n = 3 | 39 % / 27 % | 38.1 % / 26.1 % |
| 1.5.1 | Tukey, one SD three times the others, n = 3 | 8.7 % | 8.7 % |
| 1.5.1 | ANOVA, the noisy group is the smallest (3, 6, 6) | 20 % | 19.5 % |
| 1.5.0 | 1.4 switched to Kruskal-Wallis, n = 5 / n = 6 | 18 % / 21 % | 18.1 % / 21.5 % |
| 1.5.0 | false positives, 2 groups of 3, variances 4-fold: 1.4 / Welch | 9.1 % / 6.3 % | **6.0 % / 4.2 %** |

**The last row does not reproduce.** With an SD ratio of 4 instead of a
variance ratio of 4 the rates are 8.3 % and 5.6 %, closer but still lower. The
direction holds: 1.4 gave more false positives than Welch's test.

36 % and 21 % hold for a difference of 2 SD. In the same tables a difference of
1 SD is found 9.5 % and 5.6 % of the time.

## Which test for unpaired groups

`equal_sd` is what Auto runs. `recipe` lets Shapiro-Wilk and Brown-Forsythe on
the same data choose: a rank test when a group fails normality, Welch when the
variances differ, the equal-SD test otherwise. All pairs, three groups:

| Any false positive, nothing differs | n | equal_sd | welch | ranks | recipe |
| --- | --- | --- | --- | --- | --- |
| equal SD | 3 | 4.9 % | 4.1 % | 1.0 % | 4.4 % |
| equal SD | 6 | 5.0 % | 4.8 % | 3.5 % | 5.0 % |
| skewed (lognormal, CV about 42 %) | 3 | 4.7 % | 3.9 % | 1.1 % | 4.2 % |
| one SD three times the others | 3 | 8.8 % | 5.3 % | 2.4 % | 7.9 % |
| one SD three times the others | 6 | 7.7 % | 5.0 % | 4.9 % | 7.1 % |
| the noisy group has 3 values, the others 6 | 3 | 19.9 % | 6.8 % | 10.2 % | 18.4 % |

| Finds a 2 SD difference (one group shifted) | n | equal_sd | welch | ranks | recipe |
| --- | --- | --- | --- | --- | --- |
| equal SD | 3 | 36 % | 21 % | 6 % | 32 % |
| equal SD | 6 | 79 % | 73 % | 58 % | 76 % |
| skewed, shifted on the log scale | 3 | 37 % | 15 % | 5 % | 32 % |
| skewed, shifted on the log scale | 6 | 81 % | 57 % | 58 % | 71 % |

- With equal SDs the equal-SD tests keep 5 % and find the most.
- Their price is false positives when the SDs differ, and most of all when the
  noisy group is also the smallest: about 20 %. With equal group sizes the
  worst case here is 10.9 % (five groups of 3).
- The recipe does not remove that price at n = 3 (18.4 % against 19.9 %): three
  values are too few for the pre-tests to notice. With equal SDs it costs power.
- With two groups of 3, Mann-Whitney can never give P < 0.05.

## The note on unequal spread

From 1.8.1 the equal-SD test comes with a note when group sizes differ and a
smaller group varies much more than the others. It appears when a comparison's
squared standard error is at least twice what the equal-SD test takes it to be
(`SPREAD_RATIO`); P values play no part and the test is not changed. The first
group has the changed SD; all pairs, nothing differs:

| n | SD of the first group | noted | equal_sd | welch | Welch only where noted |
| --- | --- | --- | --- | --- | --- |
| 3 / 6 | ×1 | 1.3 % | 4.9 % | 5.1 % | 4.8 % |
| 3 / 6 | ×3 | 36 % | 16.7 % | 6.8 % | 14.2 % |
| 3 / 6 / 6 | ×1 | 6.6 % | 5.0 % | 5.7 % | 5.0 % |
| 3 / 6 / 6 | ×3 | 68 % | 19.9 % | 6.9 % | 11.7 % |
| 5 / 10 / 10 | ×3 | 78 % | 18.4 % | 5.1 % | 8.7 % |
| 5 / 8 | ×3 | 0 % | 12.5 % | 5.6 % | 12.5 % |

- With equal SDs the note is rare (0 to 8.9 % of tables) and heeding it leaves
  false positives at about 5 %.
- It helps but does not repair the test: it misses many tables, because a few
  values show the spread poorly. Two groups less than twofold apart in size,
  such as 5 and 8, never get it. When unequal SDs are expected, choose Welch
  before the experiment.
- Welch finds less. With 3 / 6 / 6 and equal SDs a 2 SD difference is found
  69 % of the time by the equal-SD test and 50 % by Welch.
- Groups of equal size get no note, although one SD three times the others
  gives 8.7 to 10.5 % false positives at n = 3.

## Western blot repeats

Each row is one experiment. Lanes of one experiment share an effect that the
loading control does not remove (`between`, SD on the log scale); each lane adds
its own noise (SD 0.25). Two groups:

| | n | between | independent | matched | control_is_1 |
| --- | --- | --- | --- | --- | --- |
| false positives | 3 | 0 | 4.7 % | 5.0 % | **10.8 %** |
| false positives | 3 | 0.5 | 0.7 % | 5.0 % | **11.0 %** |
| false positives | 6 | 0.5 | 0.2 % | 5.0 % | **7.6 %** |
| finds a 2-fold change | 3 | 0 | 67 % | 46 % | |
| finds a 2-fold change | 3 | 0.5 | 18 % | 46 % | |
| finds a 2-fold change | 6 | 0.5 | 44 % | 96 % | |

- `matched` (One experiment per row) keeps 5 % whatever the experiments share.
- `independent` (the default) stays at 5 % or below here, but loses most real
  differences once experiments vary more than lanes do. When rows share
  nothing, it is the better choice, by 67 % to 46 % at n = 3.
- Setting each control to 1 and then running the *unpaired* t-test doubles the
  false positives at n = 3: the control's spread is gone from the test.
- **Four groups.** `matched` uses a separate paired t-test per comparison with
  Holm, so three experiments find a 2-fold change only 19 % of the time (four:
  42 %, six: 84 %). `control_is_1` with Dunnett stays below 5 % here (4.0 to
  4.2 % at n = 3) and finds 60 %, because it pools the spread of all groups.
  Only the case where nothing differs was tested for false positives; it does
  not show that this is safe when some groups do differ.

`wb.csv` also has the paired t-test without logs. A lane SD of 0.25 is an
assumption, not a measurement; the comparison between rules depends on
`between` relative to it.

## Data Check

Warnings on 5,000 clean tables per row (2 to 6 groups of 3 to 6 values), and how
often a copy of the first group planted as the last one is reported:

| Data | Decimals | Clean tables with a warning | identical | reordered | + constant | × constant | three values |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fold change | 3 | 0.00 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| fold change | 2 | 0.14 % | 95 % | 95 % | 99 % | 99 % | 77 % |
| fold change | 1 | 0.02 % | 0 % | 0 % | 3 % | 1 % | 0 % |
| optical density | 3 | 0.02 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| optical density | 2 | 0.14 % | 92 % | 92 % | 97 % | 90 % | 81 % |
| optical density | 1 | 0.06 % | 0 % | 0 % | 5 % | 2 % | 0 % |
| percent | 1 | 0.02 % | 100 % | 100 % | 100 % | 100 % | 99 % |

- Coarse data (values around 1 with one decimal) get no warning by design:
  they repeat by chance. Identical groups are still listed as a note.
- A copy whose values are each changed by about 2 % is found in 0 to 2.3 % of
  tables. The check looks for exact copies and exact constants only.

`docs/contract/data-check.md` quotes 0 %, 0.14 % and 0.04 % for three, two and
one decimals, from an earlier run whose script was not kept. These agree.

## Not covered

Paired designs other than Western blots, two-way ANOVA, more than 10 values per
group, outliers, and values that are not independent although entered as such
(technical repeats counted as experiments).
