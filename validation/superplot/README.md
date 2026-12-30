# SuperPlot validation plan (stub)

XSTARS SuperPlot tests biological replicates. Technical measurements
(fields, cells) are not *n*.

## What this PR checks

`tests/test_superplot.py` covers:

1. Wide table (group row, biological-replicate row, technical rows), including unequal technical *n*.
2. Long table read without rewriting the input rows.
3. Default path: mean of technical measurements per biological replicate, then the existing t / ANOVA / paired tests. *n* is biological replicates. Each group needs at least 3 biological replicates.
4. Nested model only when chosen. Missing values or very unequal technical *n* add a warning; the test is not switched automatically.
5. P values of the default path match analysing the biological-replicate means with `preset="none"`.
6. Treating technical rows as *n* (`preset="none"` on the averaged-looking columns) gives a different P value.
7. Migration default is unchanged; `preset_aggregate_by_sample=True` averages by sample ID.
8. Fingerprint is of the original table (`xstars-fp-1`). Provenance adds keys only.

## Planned R / Prism comparison (not run in this PR)

Follow `validation/stats/`: data, R script, Prism export, `tests/test_validation.py`.

| Set | Design | Compare with |
| --- | --- | --- |
| S1 | Two groups, 3 biological replicates, unequal fields | Average per biological replicate, then `t.test` / Mann-Whitney |
| S2 | Three groups | ANOVA + Tukey, letters |
| S3 | Paired by biological-replicate ID | Paired t / Wilcoxon |
| S4 | Technical rows as *n* (wrong) | Show SuperPlot P ≠ un-averaged P; regression only |
| S5 | Blank field; missing biological replicate | Same as S1 after dropping empty measurements |

R: `dplyr` group means, then `t.test`, `aov` + `TukeyHSD`, `pairwise.t.test(paired=TRUE)`, same precision as `validation/stats/reference.R`.

Prism 11.2: Nested t-test “average sub-replicates first”, or paste the mean table into a Column table and run the same test as XSTARS. Nested t-test that uses every sub-replicate is a different model; compare it only with `preset_superplot_test="nested"`.

Figure checks: group-mean bars are on by default and can be turned off; small-point count = technical measurements; large-point count = biological replicates; error bars = SEM of biological-replicate means. Pixel screenshots are not the statistical acceptance.

Prism and R reference files will be added in the validation follow-up; this stub records the plan.
