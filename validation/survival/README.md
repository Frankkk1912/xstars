# Survival analysis against R

Runs XSTARS and R on the same survival tables. `data.csv` and R's output
`r_ref.csv` (versions in `r_ref_versions.txt`) are kept in git.
`tests/test_validation.py` reruns the comparison.

```bash
python validation/survival/make_data.py validation/survival/data.csv
Rscript validation/survival/reference.R validation/survival/data.csv validation/survival/r_ref.csv
PYTHONPATH=. python validation/survival/compare.py validation/survival/data.csv validation/survival/r_ref.csv validation/survival/comparison.csv
```

| XSTARS | R reference | Compared |
| --- | --- | --- |
| log-rank chi-square and P | `survdiff(..., rho = 0)` | yes |
| Gehan–Breslow–Wilcoxon | weighted log-rank, weight = number at risk | yes, against that R calculation |
| `survdiff(..., rho = 1)` | Peto & Peto modification | recorded only; not treated as Gehan–Breslow and not claimed equal to Prism |
| Median 95% CI | `survfit(..., conf.type = "log-log")` then `quantile` | yes; complementary log-log |
| Median 95% CI, R default | `survfit` default `conf.type = "log"` | recorded only; not mixed with the log-log interval |
| Point median | R's first time `S(t) <= 0.5` | yes, except a plateau at 50%, where XSTARS uses the Machin average |
| Two-group log-rank hazard ratio | `(O1/E1) / (O2/E2)` from `survdiff` | yes |

## GraphPad Prism

Prism 11.2 comparison is still required. Prism cannot run in this
environment, so no Prism export is in the repository and no Prism number is
written here. Acceptance against Prism remains open:

- log-rank chi-square and P
- Gehan–Breslow–Wilcoxon, without claiming agreement until the algorithms are checked
- median survival, including undefined and the 50% plateau
- median 95% CI by complementary log-log only
- two-group log-rank and Mantel–Haenszel hazard ratios, listed separately
- curve CI on the figure, kept separate from the median CI

Do not invent Prism numbers to close this gap.
