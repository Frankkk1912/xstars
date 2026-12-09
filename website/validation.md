# Validation

The statistics and the preset curve fits were run on the same data sets in XSTARS, R and GraphPad Prism 11.2, and every number was compared:

| Reference | Compared | Result |
| --- | --- | --- |
| R 4.5 (rstatix, multcomp, car, mvtnorm, exactRankTests) | 401 p-values and statistics | all agree |
| GraphPad Prism 11.2 | 431 p-values, statistics and epsilons | all agree |
| GraphPad Prism 11.2, curve fits | 63 IC50 and 4PL parameters, confidence limits and interpolated samples | all agree |

- **Compared:** Welch's, Student's and paired t-tests; Mann-Whitney and Wilcoxon; Welch's ANOVA with Games-Howell or Dunnett T3; one-way ANOVA with Tukey, Dunnett, Holm-Šídák or Bonferroni; Kruskal-Wallis with Dunn; repeated-measures ANOVA (Geisser-Greenhouse) with paired t-tests; Friedman with Dunn.
- **Exact p-values:** like Prism, XSTARS computes exact p-values for Mann-Whitney, Wilcoxon, Kruskal-Wallis and Friedman on small samples, ties included, up to the same sample sizes as Prism, and says in the results whether a p-value is exact.
- **Presets:** the CCK-8 IC50 curve and the ELISA 4PL standard curve, 0 standards included, agree with Prism to 2e-8, and the 95 % CIs of the IC50 (profile likelihood, Prism's default) to 1e-12. XSTARS reports both the IC50 where the curve crosses 50 % (Prism's absolute IC50) and the curve's midpoint (Prism's usual, relative IC50) ([validation/curves](https://github.com/Frankkk1912/xstars/blob/main/validation/curves/README.md)). Fold change and ΔΔCt are covered by the test suite.
- **Check it yourself:** the data, scripts, R and Prism output and the tolerances are in [validation/stats](https://github.com/Frankkk1912/xstars/blob/main/validation/stats/README.md) and [validation/curves](https://github.com/Frankkk1912/xstars/blob/main/validation/curves/README.md). The test suite reruns every comparison.
