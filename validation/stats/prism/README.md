# Comparison with GraphPad Prism

The validation data sets analysed in GraphPad Prism 11.2.0 for Mac and
compared with XSTARS. The results are in
[../README.md](../README.md#against-graphpad-prism).

```bash
python validation/stats/make_data.py validation/stats/data.csv
uv run --no-project --with openpyxl python validation/stats/make_prism.py validation/stats/data.csv validation/stats/prism
uv run python validation/stats/compare_prism.py validation/stats/data.csv validation/stats/prism/raw validation/stats/prism_comparison.csv
```

| File | What it is |
| --- | --- |
| `validation_data.pzfx` | Generated. One Column table per data set in `data.csv`, named as there. The first column is the control; in paired tables each row is one subject. |
| `validation_data.xlsx` | Generated. The same tables, one sheet each, in case Prism will not open the `.pzfx`. |
| `analyses.csv` | The 88 analyses run in Prism and their settings: 32 in round 1, 56 in round 2. |
| `raw/` | Prism's results. Round 1, copied as text: `<sheet>.main.tsv` (the ANOVA, Welch, Kruskal-Wallis or Friedman table) and `<sheet>.comparisons.tsv` (the multiple comparisons table). Round 2, read out of the Prism project: `<sheet>.json`. |

The Prism projects (`*.prism`) are not in git: Prism records the computer's
login name in them. `validation/prism_extract.py` copies each analysis's
settings and results out of a project into `raw/` and keeps only the Prism
version from the rest.

## Round 1 (2026-12-02)

Data sets `d1`-`d3` and `p1`-`p2`, the rows of `analyses.csv` with `round` 1.

1. Open `validation_data.pzfx` in Prism.
2. For each row, select its data table, choose **Analyze → One-way ANOVA
   (and nonparametric or mixed)** and set:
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

## Round 2 (2026-12-05)

The rows with `round` 2: two groups (`t1`-`t4`, `w1`-`w2`) and the overall
Kruskal-Wallis and Friedman tests (`k1`-`k32`, `f1`-`f7`). `k6`-`k32` and
`f3`-`f7` were added during the round to find where Prism stops computing an
exact P; they were opened from files holding only those tables, with the
same values as `validation_data.pzfx`.

1. Two groups: **Analyze → t tests (and nonparametric tests)**, Experimental
   Design as in `experimental_design`, two-tailed P. Leave everything else as
   Prism has it.
2. Wilcoxon on `w2` (three pairs with identical values): Prism leaves such
   pairs out by default (*use the method of Pratt* unticked, `w2 Wilcoxon`).
   Run it again with the box ticked (`w2 Wilcoxon other`).
3. Kruskal-Wallis and Friedman: **Analyze → One-way ANOVA (and
   nonparametric or mixed)**, design as in `experimental_design`, **Multiple
   Comparisons:** none. Prism may take up to a minute on the larger ones
   while it computes an exact P; let it finish.
4. Save the project and read it out:

   ```bash
   python validation/prism_extract.py "<project>.prism" validation/stats/prism/raw
   ```

   The file names come from the data table and the settings, so they match
   the rows of `analyses.csv`; anything the script does not recognise stops
   it.
