# Comparison with GraphPad Prism

The same five data sets as the R comparison, analysed in GraphPad Prism
11.2.0 for Mac and compared with XSTARS. The results are in
[../README.md](../README.md#against-graphpad-prism).

```bash
python validation/stats/make_data.py validation/stats/data.csv
uv run --no-project --with openpyxl python validation/stats/make_prism.py validation/stats/data.csv validation/stats/prism
uv run python validation/stats/compare_prism.py validation/stats/data.csv validation/stats/prism/raw validation/stats/prism_comparison.csv
```

| File | What it is |
| --- | --- |
| `validation_data.pzfx` | Generated. Five Column tables: `d1`–`d3` unpaired, `p1`–`p2` paired (each row is one subject). The first column is the control. |
| `validation_data.xlsx` | Generated. The same tables, one sheet each, in case Prism will not open the `.pzfx`. |
| `analyses.csv` | The 32 analyses run in Prism and their settings, the 19 core ones first. |
| `raw/` | Prism's results, copied as text: `<sheet>.main.tsv` (the ANOVA, Welch, Kruskal-Wallis or Friedman table) and `<sheet>.comparisons.tsv` (the multiple comparisons table) for each row of `analyses.csv`. |

The Prism project itself (`*.prism`) is not in git: Prism records the
computer's login name in it.

## How the results were made

1. Open `validation_data.pzfx` in Prism.
2. For each row of `analyses.csv`, select its data table, choose
   **Analyze → One-way ANOVA (and nonparametric or mixed)** and set:
   - **Experimental Design:** as in `experimental_design`.
   - **Repeated Measures** (paired data only): the default. With no missing
     values Prism fits a repeated-measures ANOVA with the Geisser-Greenhouse
     correction and compares each pair with its own paired error term.
   - **Multiple Comparisons:** as in `multiple_comparisons`. The control is
     the first column.
   - **Options:** the test in `test`, *Report multiplicity adjusted P value
     for each comparison* ticked, P value style *Show N digits after the
     decimal* with 15 digits, and 10 significant digits for other numbers.
3. Copy the main results tab and the **Multiple comparisons** tab as text
   and save each, unchanged, into `raw/` under the sheet name.

The two-group tests (Welch's t-test, paired t-test, Mann-Whitney, Wilcoxon)
are not part of this comparison.
