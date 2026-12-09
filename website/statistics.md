# Statistics

No more guessing which test to use. By default (Auto) XSTARS starts where GraphPad Prism does:

| | 2 Groups | ≥ 3 Groups |
| --- | --- | --- |
| Unpaired | Unpaired t-test | One-way ANOVA + Tukey (all pairs) or Dunnett (vs control) |
| Paired | Paired t-test | Repeated-measures ANOVA (Geisser-Greenhouse) + paired t-tests with Holm |

With three values per group, Welch's tests, which do not assume equal SDs, find a real difference far less often: in simulations, 21 % of true pairwise differences instead of 36 %. When the SDs clearly differ, choose **Parametric, unequal SD**. Shapiro-Wilk and Brown-Forsythe are reported in the results but do not pick the test: with a few values per group they are unreliable, and switching tests on their outcome distorts the error rate.

**Choose the test** in Run Analysis → Figure → **Statistics**:

- **Test:** Auto, Parametric (unequal SD) for Welch's t-test and Welch's ANOVA + Games-Howell or Dunnett T3, Parametric (equal SD), or Nonparametric (Mann–Whitney, Kruskal–Wallis + Dunn; Wilcoxon or Friedman + Dunn when paired).
- **Post-hoc:** only the tests that fit the other choices. There is no uncorrected option.
- **Compare:** each group vs the control, or all pairs. When exactly one group is named like a control (Control, Vehicle, NC, siNC, DMSO, Mock, 对照组, …), or a preset names one, new figures compare with it; otherwise all pairs. Comparisons with a control are corrected for those comparisons only.
- **Paired:** each row is one subject or experiment, for any number of groups. Rows with a missing value are left out and counted.

Below each comparisons table, the results sheet lists the test, whether Auto or you chose it, the overall test, and the normality and equal-variance tests. The test choice is kept with each figure but not saved as a default; Quick Run repeats it with the rest of the last analysis.

Significance brackets (`*`, `**`, `***`, `****`, or exact p-values) are drawn automatically. ✨

**Canvas size:** In Run Analysis → Figure, choose:

- **Fixed size** (default): the configured width and height, or the journal preset's.
- **Panel (width by groups):** every plot gets the same height and the same width per group (Narrow 0.5 in / Medium 0.7 in / Wide 0.9 in), so plots line up when you assemble a multi-panel figure at 100% scale.

**Y-axis:**

- **Fit brackets** (default): the y-axis extends up through the significance brackets to the next round tick. The image keeps its size; with many comparisons the bars get shorter.
- **Fit data (brackets above):** the y-axis is scaled so the tallest value fills about 80% of it (e.g. a maximum of 8 gives an axis to 10). Brackets start just above the data and may continue above the axis; the image grows taller instead of the bars getting shorter.

**Choose brackets…** (under Statistics) lets you untick individual comparisons. Like *Show "ns" labels*, this only hides brackets: p-values, multiple-comparison correction and the statistics table still include every comparison. The choice is kept with each figure but not saved as a global default, because group names change between datasets.

Brackets are stacked compactly: shorter comparisons sit lower, and comparisons that don't overlap share a row. Every selected comparison is always drawn. With many comparisons XSTARS shows a notice suggesting a taller figure, hiding `ns`, or comparing against a control. Hiding `ns` changes display only, not p-values or multiple-comparison correction. Exports keep the full canvas instead of tightly cropping it.
