# Statistics validation against R and GraphPad Prism

Runs XSTARS and R on the same data sets and compares every p-value.
`data.csv`, R's output `r_ref.csv` (versions in `r_ref_versions.txt`) and
Prism's output in `prism/raw` are kept in git, so the results do not depend
on NumPy's random stream or on having R or Prism. `tests/test_validation.py`
reruns both comparisons with the test suite.

```bash
python validation/stats/make_data.py validation/stats/data.csv
Rscript validation/stats/reference.R validation/stats/data.csv validation/stats/r_ref.csv
PYTHONPATH=. python validation/stats/compare.py validation/stats/data.csv validation/stats/r_ref.csv validation/stats/comparison.csv
```

R 4.5.2 with rstatix, multcomp, car and mvtnorm; `reference.R` writes the
exact versions to `r_ref_versions.txt`.

| XSTARS | R reference | Agreement |
| --- | --- | --- |
| Welch's ANOVA | `oneway.test(var.equal = FALSE)` | 1e-14 |
| Games-Howell | `rstatix::games_howell_test` | 1e-8 |
| One-way ANOVA, Tukey | `aov`, `TukeyHSD` | 1e-11 |
| Dunnett (exact) | `multcomp::glht`, Dunnett | 1.3e-4, R's randomised quadrature |
| Dunnett T3 | studentized maximum modulus from `mvtnorm::pmvt` | 1.6e-5, R's randomised quadrature |
| Bonferroni, Holm-Šídák (pooled t) | `pairwise.t.test(pool.sd = TRUE)` | 1e-15 |
| Kruskal-Wallis, Dunn | `kruskal.test`, `rstatix::dunn_test` | 1e-15 |
| Repeated-measures ANOVA, Geisser-Greenhouse | `car::Anova` | 1e-14 |
| Paired t-tests, Holm | `pairwise.t.test(paired = TRUE)`, `p.adjust` | 1e-15 |
| Friedman | `friedman.test` | 1e-15 |
| Dunn after Friedman | `scikit_posthocs.posthoc_siegel_friedman` | exact |

Dunnett T3 uses the Welch df rounded to the nearest whole number, as
Dunnett's tables and GraphPad Prism do; `pmvt` also takes whole-number df
only.

## Against GraphPad Prism

GraphPad Prism 11.2.0 for Mac ran 32 analyses on the same five data sets;
how, and the raw output, are in [prism/README.md](prism/README.md). Prism
shows P values to 15 decimals and other numbers to 10 significant digits.
216 numbers were compared:

| Quantity | Compared | Largest difference |
| --- | --- | --- |
| Statistic: Welch's W, F, RM ANOVA F, Kruskal-Wallis, Friedman | 32 | within Prism's 10 significant digits |
| Overall P | 28 | 8e-15 |
| Brown-Forsythe P | 12 | 3e-15 |
| Geisser-Greenhouse epsilon | 4 | 1e-11 |
| Tukey | 19 | 1.2e-11 |
| Games-Howell | 19 | 5.6e-9 |
| Dunnett | 9 | 6e-14 |
| Bonferroni (pooled and paired) | 33 | 3e-13 |
| Holm-Šídák | 9 | 2e-14 |
| Dunn (after Kruskal-Wallis and Friedman) | 42 | 7e-13 |
| Dunnett T3 | 9 | 1e-10 |

One difference: for small samples without ties Prism reports an exact P
for Kruskal-Wallis and Friedman. For `d1` (Kruskal-Wallis, three groups of
six) and `p2` (Friedman, six subjects, three conditions) that is 0.755 and
0.430. XSTARS, like R's `kruskal.test` and `friedman.test`, uses the
chi-square approximation: 0.738 and 0.311. The test statistics agree; these
four rows (two data sets, all pairs and vs control) are not counted above.
