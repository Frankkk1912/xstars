# Ratio tests for Western blots with one membrane per experiment

From 1.8 the WB preset has the option **Each row is one membrane**
(`preset_wb_membranes`): each membrane is one experiment. It divides each row
by its own control and tests the log of the ratios target ÷ loading control,
matched by row: the ratio paired t-test for
two groups, repeated-measures ANOVA (Geisser-Greenhouse) on the logs for
more, followed by ratio paired t-tests. Dividing every row by the mean of
the controls instead gives the same P values.

`compare.py` gives XSTARS the raw bands as a labeled table (target rows,
then GAPDH rows), as a user selects them in Excel, runs both normalizations
and compares them with R. `data.csv` (8 data sets, 3 to 6 membranes, 2 to
5 groups; membranes differ in transfer and exposure) and R's output
`r_ref.csv` are kept in git; `tests/test_validation.py` reruns the
comparison.

```bash
python validation/wbratio/make_data.py validation/wbratio/data.csv
Rscript validation/wbratio/reference.R validation/wbratio/data.csv validation/wbratio/r_ref.csv
PYTHONPATH=. python validation/wbratio/compare.py validation/wbratio/data.csv validation/wbratio/r_ref.csv validation/wbratio/comparison.csv
```

| XSTARS | R reference | Compared | Largest difference |
| --- | --- | --- | --- |
| Ratio paired t-test: t and P | `t.test(log(b), log(a), paired = TRUE)` | 12 | 4e-15 |
| Wilcoxon on log ratios, exact P | `wilcox.test(paired = TRUE, exact = TRUE)` | 6 | none |
| RM ANOVA on logs: F, Geisser-Greenhouse epsilon and P | `car::Anova` | 26 | 5e-14 |
| Ratio paired t-tests vs control, Holm | `t.test(paired = TRUE)`, `p.adjust("holm")` | 28 | 6e-16 |
| Friedman statistic | `friedman.test` | 10 | 9e-15 |

82 numbers, all within 5e-14 (R 4.3.3, car 3.1.2). With fewer membranes
than groups (`r6`: 4 groups on 3 membranes, a b c d × 3) R's `car` gives no
Geisser-Greenhouse correction; Prism does, and agrees with XSTARS.

## GraphPad Prism

GraphPad Prism 11.2.0 for Mac ran the 8 analyses in `prism/analyses.csv`
(2026-12-21); the results are in `prism/raw`.

```bash
python validation/wbratio/make_prism.py validation/wbratio/data.csv validation/wbratio/prism
python validation/prism_extract.py "wbratio (Autosaved).prism" validation/wbratio/prism/raw
PYTHONPATH=. python validation/wbratio/compare_prism.py validation/wbratio/data.csv validation/wbratio/prism/raw validation/wbratio/prism_comparison.csv
```

1. Open `prism/wbratio.pzfx` in Prism: one Column table per data set, one
   row per membrane. Two groups (`r1` to `r3`): the ratios target ÷
   loading control. More groups (`r4 log` to `r8 log`): their natural logs.
2. Two groups: **Analyze → t tests**, Paired, Gaussian, *Ratio paired t
   test* (Prism 11: Paired + Lognormal), two-tailed.
3. More groups: **Analyze → One-way ANOVA**, each row matched, Gaussian,
   no sphericity assumed (Geisser-Greenhouse). **Multiple Comparisons:**
   each column with the control column. **Options:** Bonferroni.
4. Read Prism's `wbratio (Autosaved).prism` with `prism_extract.py`. The
   project stays out of git: Prism records the computer's login name in it.

XSTARS runs each data set from the raw bands with that option on, once for each
normalization (each row's own control, the mean of the controls), so every
Prism number is checked twice.

| XSTARS | Prism | Compared | Largest difference |
| --- | --- | --- | --- |
| Ratio paired t-test: t and P | Ratio paired t test | 12 | 3e-14 |
| RM ANOVA on logs: F, Geisser-Greenhouse epsilon and P | RM one-way ANOVA, no sphericity assumed | 30 | 6e-15 |
| Each group vs control: t and Bonferroni P | Bonferroni, each column with the control | 56 | 1.1e-13 |

98 results, 0 failed. `r6` (4 groups on 3 membranes): F 4.7705,
epsilon 0.3735, P 0.1486 in both.
