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

R 4.5.2 with rstatix, multcomp, car, mvtnorm and exactRankTests;
`reference.R` writes the exact versions to `r_ref_versions.txt`.

| XSTARS | R reference | Agreement |
| --- | --- | --- |
| Welch's ANOVA | `oneway.test(var.equal = FALSE)` | 1e-14 |
| Games-Howell | `rstatix::games_howell_test` | 1e-8 |
| One-way ANOVA, Tukey | `aov`, `TukeyHSD` | 1e-11 |
| Dunnett (exact) | `multcomp::glht`, Dunnett | 8e-7, R's randomised quadrature |
| Dunnett T3 | studentized maximum modulus from `mvtnorm::pmvt` | 1e-6, R's randomised quadrature |
| Bonferroni, Holm-Šídák (pooled t) | `pairwise.t.test(pool.sd = TRUE)` | 1e-15 |
| Kruskal-Wallis statistic, chi-square P, Dunn | `kruskal.test`, `rstatix::dunn_test` | 1e-13 |
| Repeated-measures ANOVA, Geisser-Greenhouse | `car::Anova` | 1e-14 |
| Paired t-tests, Holm | `pairwise.t.test(paired = TRUE)`, `p.adjust` | 1e-15 |
| Friedman statistic, chi-square P | `friedman.test` | 1e-14 |
| Dunn after Friedman | `scikit_posthocs.posthoc_siegel_friedman` | exact |
| Welch's and Student's t-test, paired t-test | `t.test` | 1e-14 |
| Mann-Whitney, exact P (ties included) | `exactRankTests::wilcox.exact` | 2e-16 |
| Wilcoxon matched pairs, exact P (ties and zero differences included) | `exactRankTests::wilcox.exact` | exact |

401 numbers on 18 data sets: `d1`-`d3` and `p1`-`p2` (round 1), and
`t1`-`t4` and `w1`-`w2` (two groups, with and without ties and zero
differences), `k1`-`k5` and `f1`-`f2` (Kruskal-Wallis and Friedman sizes
around Prism's limit for exact P values) added for round 2. The data sets
`k6`-`k32` and `f3`-`f7` only find where Prism stops computing an exact P
(`exact_limit_probe` in `data.csv`); some have groups of one value, so they
are compared with Prism alone. The Dunnett and Dunnett T3 references are
integrated with 2 million points; R's default leaves an error of about 1e-4.

Kruskal-Wallis and Friedman P values are compared with R only where XSTARS
uses the chi-square approximation. Where the data are small enough, XSTARS
computes the exact P value as Prism does (see below); R's `kruskal.test` and
`friedman.test` have no exact option, so those are compared with Prism and,
in `tests/test_exact.py`, with a count of every arrangement.

Dunnett T3 uses the Welch df rounded to the nearest whole number, as
Dunnett's tables and GraphPad Prism do; `pmvt` also takes whole-number df
only.

## Against GraphPad Prism

GraphPad Prism 11.2.0 for Mac ran 88 analyses on the same data sets: 32 in
round 1 (2026-12-02: three or more groups) and 56 in round 2 (2026-12-05: two
groups, and the exact P values of Kruskal-Wallis and Friedman). How, and the
raw output, are in [prism/README.md](prism/README.md). Round 1 was copied
from Prism as text (P values to 15 decimals, other numbers to 10 significant
digits); round 2 was read out of the Prism project at full precision. 431
numbers were compared and all agree.

Round 1, 230 numbers:

| Quantity | Compared | Largest difference |
| --- | --- | --- |
| Statistic: Welch's W, F, RM ANOVA F, Kruskal-Wallis, Friedman | 32 | within Prism's 10 significant digits |
| Overall P | 32 | 8e-15 |
| Exact or approximate P, as Prism chose | 10 | same on all |
| Brown-Forsythe P | 12 | 3e-15 |
| Geisser-Greenhouse epsilon | 4 | 1e-11 |
| Tukey | 19 | 1.2e-11 |
| Games-Howell | 19 | 5.6e-9 |
| Dunnett | 9 | 6e-14 |
| Bonferroni (pooled and paired) | 33 | 3e-13 |
| Holm-Šídák | 9 | 2e-14 |
| Dunn (after Kruskal-Wallis and Friedman) | 42 | 7e-13 |
| Dunnett T3 | 9 | 1e-10 |

Round 2, 201 numbers:

| Quantity | Compared | Largest difference |
| --- | --- | --- |
| t: Welch's, Student's, paired | 10 | 4e-16 |
| Mann-Whitney U, Wilcoxon rank sum | 6 | none |
| Kruskal-Wallis and Friedman statistic | 39 | 3e-14 |
| P value | 55 | 9e-14; the 25 exact ones identical |
| Exact or approximate P, as Prism chose | 45 | same on all |
| Approximate P of every rank test (Prism reports it beside the exact one) | 45 | 9e-14 |
| Wilcoxon with the Pratt method (`xstars.exact` only) | 1 | none |

The last row is the other way Prism offers to handle pairs with no
difference. XSTARS uses Prism's default, which leaves them out; `w2` has
three such pairs and agrees both ways.

XSTARS computes exact P values for the rank tests where Prism does, ties
included, and the approximation elsewhere:

| Test | Exact P while | Source |
| --- | --- | --- |
| Mann-Whitney | the smaller group has at most 100 values | Prism 11 Statistics Guide |
| Wilcoxon matched pairs | there are fewer than 200 pairs | Prism 11 Statistics Guide |
| Friedman | (conditions!)^subjects is at most 10^9 | Prism 11 Statistics Guide; `f1`-`f7` agree |
| Kruskal-Wallis | there are at most 22 values and N!/(n1!...nk!) is at most 2 x 10^9 | measured on `k1`-`k32` |

GraphPad does not say when Prism stops computing an exact Kruskal-Wallis P,
so round 2 measured it. With 23 values or more Prism always approximates,
even for groups of 2, 2 and 19 (53,130 arrangements) and with 3, 4 or 5
groups. With 22 values or fewer it computed groups of 2, 4, 7 and 7
(1,995,364,800 arrangements) exactly, and approximated 1, 2, 3, 3, 3, 4
(2,018,016,000) and 2, 4, 4, 12 (2,036,934,900). XSTARS follows this rule.
Near the limit, six or seven groups of different sizes take XSTARS up to
20 seconds; usual designs (three to five groups of three to seven) take
well under one.

The approximations match Prism's too: chi-square for Kruskal-Wallis and
Friedman, and the normal approximation with continuity correction for
Mann-Whitney and Wilcoxon.
