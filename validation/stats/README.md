# Statistics validation against R

Runs XSTARS and R on the same data sets and compares every p-value.

```bash
python validation/stats/make_data.py validation/stats/data.csv
Rscript validation/stats/reference.R validation/stats/data.csv validation/stats/r_ref.csv
PYTHONPATH=. python validation/stats/compare.py validation/stats/data.csv validation/stats/r_ref.csv validation/stats/comparison.csv
```

R packages: rstatix, multcomp, car, mvtnorm.

| XSTARS | R reference | Agreement |
| --- | --- | --- |
| Welch's ANOVA | `oneway.test(var.equal = FALSE)` | 1e-14 |
| Games-Howell | `rstatix::games_howell_test` | 1e-8 |
| One-way ANOVA, Tukey | `aov`, `TukeyHSD` | 1e-11 |
| Dunnett (exact) | `multcomp::glht`, Dunnett | 1.3e-4, R's randomised quadrature |
| Dunnett T3 | studentized maximum modulus from `mvtnorm::pmvt` | 1.6e-5 at whole-number df |
| Bonferroni, Holm-Šídák (pooled t) | `pairwise.t.test(pool.sd = TRUE)` | 1e-15 |
| Kruskal-Wallis, Dunn | `kruskal.test`, `rstatix::dunn_test` | 1e-15 |
| Repeated-measures ANOVA, Geisser-Greenhouse | `car::Anova` | 1e-14 |
| Paired t-tests, Holm | `pairwise.t.test(paired = TRUE)`, `p.adjust` | 1e-15 |
| Friedman | `friedman.test` | 1e-15 |
| Dunn after Friedman | `scikit_posthocs.posthoc_siegel_friedman` | exact |

`pmvt` takes whole-number degrees of freedom only, so Dunnett T3 is compared
at rounded df; XSTARS itself uses the unrounded Welch df.
