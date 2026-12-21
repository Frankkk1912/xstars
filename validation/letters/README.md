# Letter marks against R's multcompView

XSTARS writes letters (a, b, ab) from the pairwise comparisons it already
made; the P values are not touched. This checks the letters themselves on
312 patterns of which pairs differ: every pattern of 3 and 4 groups, 120
random patterns of 5 to 9 groups, and 120 patterns from Tukey's test on
random data. `patterns.csv` and R's letters in `r_ref.csv` (versions in
`r_ref_versions.txt`) are kept in git; `tests/test_validation.py` reruns
the comparison with the test suite.

```bash
python validation/letters/make_patterns.py validation/letters/patterns.csv
Rscript validation/letters/reference.R validation/letters/patterns.csv validation/letters/r_ref.csv
PYTHONPATH=. python validation/letters/compare.py validation/letters/patterns.csv validation/letters/r_ref.csv
```

Checked on every pattern:

- The letters are valid: two groups share a letter exactly when they do
  not differ.
- The same groups stand under one letter as in
  `multcompView::multcompLetters` (the insert-absorb algorithm of Piepho
  2004).
- Each group gets the same letters as from multcompView with the groups
  listed by mean, largest first, so the largest mean gets "a".

In 38 of the random patterns three or more letters start at the same
group. multcompView leaves such letters partly unsorted; XSTARS sorts them
by the groups they cover, so there the letter names are not compared (the
groups under each letter still are). None of the Tukey patterns is one of
these.
