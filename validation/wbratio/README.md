# Ratio tests for paired Western blots

From 1.8 a WB analysis with **Paired** on (each row one experiment, e.g. one
membrane each) divides each row by its own control and tests the log of the
ratios target ÷ loading control, paired by row: the ratio paired t-test for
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
Geisser-Greenhouse correction; that case is left to the comparison with
GraphPad Prism (`make_prism.py` writes the tables and the analyses to run).
