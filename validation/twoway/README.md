# Two-way ANOVA against R and GraphPad Prism

Runs XSTARS, R and GraphPad Prism on the same two-factor tables and compares
every number. `data.csv`, R's output `r_ref.csv` with the versions in
`r_ref_versions.txt`, and Prism's results in `prism/raw` are kept in git;
`tests/test_validation.py` reruns both comparisons with the test suite.

## Against R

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
| Two columns (`b1`, `u3`): the one comparison of each row, all rows as one family, Šídák, Bonferroni and Holm-Šídák P | `summary(pairs(emm), by = NULL, adjust = "sidak")`, `"bonferroni"`, step-down Šídák | 1e-14 |
| Lowercase letters within each row | `multcompView::multcompLetters` on the Tukey P values, largest mean first | identical |
| Rows compared: estimated marginal means, t and Tukey P | `pairs(emmeans(fit, ~ row))` | 1e-11 |
| Uppercase letters over the rows | `multcompLetters` on those P values | identical |

765 results on 8 data sets: three balanced designs (`b1` 2 × 2, `b2` 3 × 4,
`b3` 6 × 4 with three replicates), three unbalanced ones where only Type III
matches Prism and SPSS (`u1` 2 × 3, `u2` 3 × 3 with a crossing interaction,
`u3` 4 × 2 with cells of 2 to 8 values and unequal spread), one with no
effect (`n1`) and one of whole numbers with ties (`s1`).

## Against GraphPad Prism

GraphPad Prism 11.2.0 for Mac ran 27 two-way ANOVAs on the same data sets
(2026-12-20). The settings of each are in `prism/analyses.csv`, the results
in `prism/raw`.

```bash
python validation/twoway/make_prism.py validation/twoway/data.csv validation/twoway/prism
python validation/prism_extract.py "twoway (Autosaved).prism" validation/twoway/prism/raw
PYTHONPATH=. python validation/twoway/compare_prism.py validation/twoway/data.csv validation/twoway/prism/raw validation/twoway/prism_comparison.csv
```

1. Open `prism/twoway.pzfx` in Prism: one Grouped table per data set, rows
   are the row factor, replicates sit side by side in subcolumns.
2. For each row of `analyses.csv`: **Analyze → Two-way ANOVA (or mixed
   model)**, no matching, full model with interaction. **Multiple
   Comparisons** as in `what_to_compare` and `comparisons`; Prism's own
   choice *One family per row* is left as it is (a table with two columns
   has *One family for all the comparisons* and no other choice).
   **Options:** the test in `test`; everything else as Prism has it.
3. Prism keeps `twoway (Autosaved).prism` beside the file. Read it out with
   `prism_extract.py`. The project itself stays out of git: Prism records
   the computer's login name in it.

| XSTARS | Prism | Compared | Largest difference |
| --- | --- | --- | --- |
| Sums of squares, DF, F and P of rows, columns and interaction; residual SS and DF | ANOVA table (Prism labels it Type III when the cells differ in size) | 112 | 1.5e-14 relative |
| Columns within each row, t | Difference / SE of difference, simple effects within rows | 211 | 3.1e-14 relative |
| Tukey P, one family per row | Tukey, one family per row | 90 | 5.1e-12, Prism's Tukey integral |
| Dunnett P, each column against the first | Dunnett, one family per row | 49 | 4.3e-14 |
| Bonferroni P, one family per row | Bonferroni | 27 | 1.6e-13 |
| Holm-Šídák P, one family per row | Holm-Šídák | 27 | 5.0e-14 |
| Two columns (`b1`, `u3`): Šídák P, all rows as one family | Šídák, Prism's own choice for such a table | 6 | 5.8e-14 |
| Two columns: Bonferroni (`b1`) and Holm-Šídák (`u3`) P, all rows as one family | Bonferroni, Holm-Šídák | 2 + 4 | 5.8e-14 |
| Two columns: Šídák P | 1 − (1 − P)^rows from Prism's uncorrected P (Fisher's LSD) | 6 | 5.9e-14 |
| Rows compared: marginal means, t and Tukey P | Compare row means (main row effect), Tukey | 3 × 30 | 3.3e-12 (P) |

624 results, all within the tolerance: a relative 1e-9 (1e-13 absolute for P
values near zero) and 1e-11 absolute for Tukey P values, which Prism, like
R, integrates numerically; Prism also reports no P below 1e-15.

**Two columns.** With two columns each row holds a single comparison, and a
family of one would correct nothing. Prism then offers only *One family for
all the comparisons* and corrects across the rows, with Šídák unless
Bonferroni or Holm-Šídák is chosen. XSTARS does the same (decided
2026-12-20; before that it left these P values uncorrected). With three or
more columns both programs use one family per row.

**The statistic.** For Tukey both programs report q (t × √2); for Dunnett,
Šídák, Bonferroni and Holm-Šídák Prism reports |t|. The comparison uses t
(difference / SE) for every test.

Prism's Dunnett P agrees with XSTARS to 4e-14, far closer than R's
`mvtnorm` (2e-4): both compute the Dunnett distribution directly.
