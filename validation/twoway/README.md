# Two-way ANOVA against R

Runs XSTARS and R on the same two-factor tables and compares every number.
`data.csv`, R's output `r_ref.csv` and the versions in `r_ref_versions.txt`
are kept in git; `tests/test_validation.py` reruns the comparison with the
test suite.

```bash
python validation/twoway/make_data.py validation/twoway/data.csv
Rscript validation/twoway/reference.R validation/twoway/data.csv validation/twoway/r_ref.csv
PYTHONPATH=. python validation/twoway/compare.py validation/twoway/data.csv validation/twoway/r_ref.csv validation/twoway/comparison.csv
```

R 4.3.3 with car 3.1.2, emmeans 1.10.0, multcompView 0.1.9.

| XSTARS | R reference | Agreement |
| --- | --- | --- |
| Sums of squares, DF, F and P of rows, columns and interaction (Type III) | `car::Anova(lm(value ~ row * column), type = 3)` with sum-to-zero contrasts | 1e-12 |
| Partial eta squared | SS / (SS + SS residual) from the same table | 1e-15 |
| Columns within each row, t (pooled error) | `pairs(emmeans(fit, ~ column \| row))` | 1e-13 |
| Tukey P, one family per row | the same, `adjust = "tukey"` | 1e-11, R's `ptukey` |
| Bonferroni P, one family per row | the same, `adjust = "bonferroni"` | 1e-14 |
| Holm-Šídák P, one family per row | step-down Šídák on the unadjusted P values | 1e-14 |
| Dunnett P, each column against the first | `contrast(emm, "trt.vs.ctrl", adjust = "mvt")` | 2e-4, R's randomised quadrature |
| Lowercase letters within each row | `multcompView::multcompLetters` on the Tukey P values, largest mean first | identical |
| Rows compared: estimated marginal means, t and Tukey P | `pairs(emmeans(fit, ~ row))` | 1e-11 |
| Uppercase letters over the rows | `multcompLetters` on those P values | identical |

771 results on 8 data sets: three balanced designs (`b1` 2 × 2, `b2` 3 × 4,
`b3` 6 × 4 with three replicates), three unbalanced ones where only Type III
matches Prism and SPSS (`u1` 2 × 3, `u2` 3 × 3 with a crossing interaction,
`u3` 4 × 2 with cells of 2 to 8 values and unequal spread), one with no
effect (`n1`) and one of whole numbers with ties (`s1`).

The comparison with GraphPad Prism is still to be run.
