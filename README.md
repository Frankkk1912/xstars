<h1 align="center">✨ XSTARS</h1>

<p align="center">
  <strong>Excel-based Statistics Tool for Analysis, Rapid Significance - in one click</strong><br>
  <em>See the stars in your data.</em>
</p>

<p align="center">
  🔄 Zero switching · 🧠 Zero barrier · 💰 Zero cost
</p>
<p align="center">
  <a href="https://github.com/Frankkk1912/xstars/releases">📥 Download Installer</a> ·
  <a href="README.zh-CN.md">🇨🇳 中文文档</a> ·
  <a href="#-quick-start">🚀 Quick Start</a> ·
  <a href="https://youtu.be/RYQnUziHH7Q?si=7PG5P3-cC38gZ2YY"> 📺 Demo Video</a> ·
</p>

---

## 🤔 Why XSTARS?

> 🎓 Your lab meeting is tomorrow. You just finished a Western blot and the band intensities are in Excel. Now you need to: open Prism, paste the data, pick the right statistical test, tweak the figure style, export it, paste it into your slides… An hour later, you've spent more time on the figure than on the experiment itself.
>
> **What if all of that took just one click — right inside Excel?**

**XSTARS** is a free Excel add-in that generates publication-quality charts with automatic statistical testing — directly inside your spreadsheet. No new software to learn, no data to export, no code to write.

### 😩 The Problem

| Pain point | Before XSTARS |
| --- | --- |
| 🔀 Tool switching | Copy data from Excel → paste into Prism/R → make figure → paste back into manuscript |
| 🤯 Choosing statistics | "Should I use t-test or Mann-Whitney?" — manually check normality, decide, hope it's right |
| 💸 Cost | GraphPad Prism: ~$300/year (student), ~$600+ (academic). Or use a pirated copy and worry |
| 📚 Learning curve | R/Python: weeks of learning. Prism: a new interface to master |

### 💡 The Solution — Three Zeros

| | What it means |
| --- | --- |
| 🔄 **Zero Switching** | Select data in Excel → click → figure appears in Excel. Your data never leaves |
| 🧠 **Zero Barrier** | Picks a robust test, finds your control group and draws significance brackets. You don't have to choose, but you can |
| 💰 **Zero Cost** | Free and open-source. One installer, no Python required, no license fees |

---

## 🎬 Demo

### ⚡ Quick Run — One click, instant figure

Quick Run repeats the last analysis you ran from the settings window, with the same preset, control, blank, reference and statistical test. Set up the first plate of a series once, then each of the others takes one click.

![Quick Run Demo](assets/quick_run.gif)

---

## ⚔️ XSTARS vs. Alternatives

| | XSTARS | GraphPad Prism | R / Python |
| --- | :---: | :---: | :---: |
| **💰 Price** | 🟢 Free | 🔴 ~$300–600/yr | 🟢 Free |
| **📊 Works inside Excel** | ✅ | ❌ | ❌ |
| **🖱️ No coding required** | ✅ | ✅ | ❌ |
| **📦 No Python/R install** | ✅ (standalone installer: `.exe` / `.pkg`) | N/A | ❌ |
| **🤖 Auto stat test selection** | ✅ | ❌ Manual | ❌ Manual |
| **📐 Significance brackets** | ✅ Automatic | ⚠️ Manual placement | ❌ Code required |
| **🧪 Experiment presets** | ✅ WB, qPCR, CCK-8, ELISA, LDH, dual luciferase, migration / colony | ❌ | ❌ Build your own |
| **🎨 Journal-matched themes** | ✅ 3 styles × 3 sizes × 6 palettes, set from the ribbon | ⚠️ Limited | ❌ Code required |
| **⏱️ Learning time** | 🟢 Minutes | 🟡 Hours | 🔴 Weeks |

> 💬 XSTARS is not trying to replace Prism for every use case. It focuses on the **most common lab scenario**: you finished an experiment, your data is in Excel, and you need a publication-quality figure with correct statistics — fast.

---

## ✅ Validation — Checked against R and GraphPad Prism

The statistics and the preset curve fits were run on the same data sets in XSTARS, R and GraphPad Prism 11.2, and every number was compared:

| Reference | Compared | Result |
| --- | --- | --- |
| R 4.5 (rstatix, multcomp, car, mvtnorm, exactRankTests) | 401 p-values and statistics | all agree |
| GraphPad Prism 11.2 | 431 p-values, statistics and epsilons | all agree |
| GraphPad Prism 11.2, curve fits | 63 IC50 and 4PL parameters, confidence limits and interpolated samples | all agree |
| GraphPad Prism 11.2, two-way ANOVA (from 1.8) | 624 sums of squares, F, t and P values and row means | all agree |
| R 4.3 (car, emmeans, multcompView), two-way ANOVA | 765 sums of squares, F, p-values and letters | all agree |
| R 4.3 (multcompView), letter marks | 312 patterns of significant pairs | all agree |
| GraphPad Prism 11.2, Western blot ratios matched by experiment (from 1.8) | 98 t, F, epsilon and P values (49, each checked for both normalizations) | all agree |
| R 4.3 (car), Western blot ratios matched by experiment | 82 t, F, epsilon, P values and Friedman statistics (41, each for both normalizations) | all agree |

- **Compared:** Welch's, Student's and paired t-tests; Mann-Whitney and Wilcoxon; Welch's ANOVA with Games-Howell or Dunnett T3; one-way ANOVA with Tukey, Dunnett, Holm-Šídák or Bonferroni; Kruskal-Wallis with Dunn; repeated-measures ANOVA (Geisser-Greenhouse) with paired t-tests; Friedman with Dunn.
- **Exact p-values:** like Prism, XSTARS computes exact p-values for Mann-Whitney, Wilcoxon, Kruskal-Wallis and Friedman on small samples, ties included, up to the same sample sizes as Prism, and says in the results whether a p-value is exact.
- **Presets:** the CCK-8 IC50 curve and the ELISA 4PL standard curve, 0 standards included, agree with Prism to 2e-8, and the 95 % CIs of the IC50 (profile likelihood, Prism's default) to 1e-12. XSTARS reports both the IC50 where the curve crosses 50 % (Prism's absolute IC50) and the curve's midpoint (Prism's usual, relative IC50) ([validation/curves](validation/curves/README.md)). Fold change and ΔΔCt are covered by the test suite.
- **Two-way ANOVA (from 1.8):** Type III sums of squares, the comparisons within each cluster on the pooled error (Tukey, Dunnett, Holm-Šídák, Bonferroni), the comparison of clusters through estimated marginal means and both sets of letters agree with R on balanced and unbalanced designs ([validation/twoway](validation/twoway/README.md), [validation/letters](validation/letters/README.md)). GraphPad Prism 11.2 gives the same ANOVA table, comparisons and row means on the same data sets. With only two columns a cluster holds a single comparison, so XSTARS corrects across all clusters as one family (Šídák), which is also what Prism does ([details](validation/twoway/README.md#against-graphpad-prism)).
- **Western blot, one experiment per row (from 1.8):** with **One experiment per row** chosen, the ratio paired t-test, repeated-measures ANOVA on the log ratios and the comparisons with the control agree with Prism and R, whether each row is divided by its own control or by the mean of the controls. That includes a b c d on 3 membranes (fewer membranes than groups), where R's car gives no Geisser-Greenhouse correction and Prism does ([validation/wbratio](validation/wbratio/README.md)).
- **Check it yourself:** the data, scripts, R and Prism output and the tolerances are in [validation/stats](validation/stats/README.md) and [validation/curves](validation/curves/README.md). The test suite reruns every comparison.

---

## 🧰 Features

### 📊 Chart Types

- **Bar** — Mean bars with error bars (SEM / SD / 95% CI)
- **Violin** — Distribution shape
- **Box** — Median and quartiles
- **Line** — Group means connected by lines

Individual data points are a **Data points** switch under Chart Type on the Figure tab. With **Paired** ticked, each subject's values are joined by a thin gray line.

### 🤖 Automatic Statistical Testing

No more guessing which test to use. By default (Auto) XSTARS starts where GraphPad Prism does:

| | 2 Groups | ≥ 3 Groups |
| --- | --- | --- |
| Unpaired | Unpaired t-test | One-way ANOVA + Tukey (all pairs) or Dunnett (vs control) |
| Paired | Paired t-test | Repeated-measures ANOVA (Geisser-Greenhouse) + paired t-tests with Holm |
| WB preset, one experiment per row | Ratio paired t-test | Repeated-measures ANOVA on the logs + ratio paired t-tests with Holm |

With three values per group, Welch's tests, which do not assume equal SDs, find a real difference far less often: in simulations with three groups, they find a true difference of 2 SD 21 % of the time instead of 36 % ([validation/simulations](validation/simulations/README.md)). When the SDs clearly differ, choose **Parametric, unequal SD**. Shapiro-Wilk and Brown-Forsythe are reported in the results but do not pick the test: with a few values per group they are unreliable, and switching tests on their outcome distorts the error rate.

**Choose the test** in Run Analysis → Figure → **Statistics**:

- **Test:** Auto, Parametric (unequal SD) for Welch's t-test and Welch's ANOVA + Games-Howell or Dunnett T3, Parametric (equal SD), or Nonparametric (Mann–Whitney, Kruskal–Wallis + Dunn; Wilcoxon or Friedman + Dunn when paired).
- **Post-hoc:** only the tests that fit the other choices. There is no uncorrected option.
- **Compare:** each group vs the control, or all pairs. When exactly one group is named like a control (Control, Vehicle, NC, siNC, DMSO, Mock, 对照组, …), or a preset names one, new figures compare with it; otherwise all pairs. Comparisons with a control are corrected for those comparisons only.
- **Paired:** each row is one subject or experiment, for any number of groups. Rows with a missing value are left out and counted. The WB preset has **Replicates are** instead.

Below each comparisons table, the results sheet lists the test, whether Auto or you chose it, the overall test, and the normality and equal-variance tests. The test choice is kept with each figure but not saved as a default; Quick Run repeats it with the rest of the last analysis.

Significance brackets (`*`, `**`, `***`, `****`, or exact p-values) are drawn automatically. ✨

**Letters (a, b, ab)**, from 1.8: under **Annotation Format**, choose *Letters* to mark each group with a letter instead of brackets. Groups that share a letter are not significantly different; `a` goes to the largest mean. The letters come from the same adjusted p-values as the brackets (all pairs, P < alpha), so no extra test is run, and the results sheet gets a Letters row. Letters need every pair compared, so Compare is set to all pairs.

### 🧮 Grouped Chart and Two-way ANOVA

![Letters, a grouped chart with letters, and the same chart with brackets](assets/v180_grouped.png)

From 1.8 a table with two factors is drawn as one grouped chart. Put the first factor in the first column (rows with the same label are replicates) and the second factor in the other columns, then tick **Run Analysis → Figure → Grouped Chart → One chart, first column = clusters**. Each label becomes a cluster of bars, boxes or violins and each column keeps its color.

| Statistics | What runs | Default for |
| --- | --- | --- |
| **Two-way ANOVA** | Rows, columns and interaction (Type III sums of squares, as Prism and SPSS), with F, P and partial eta squared. The columns are compared within each cluster on the model's pooled error, one family of comparisons per cluster: Tukey for all pairs, Dunnett against the control, or Holm-Šídák / Bonferroni. With only two columns each cluster has one comparison, and the comparisons of all clusters are corrected together as one family (Šídák, or Holm-Šídák / Bonferroni if chosen), as in Prism. | General data |
| **Each cluster separately** | The usual one-way analysis inside every cluster, for clusters that are separate experiments. | WB and qPCR (one cluster per protein or gene) |

- **Letters between clusters (A, B)**, off by default: a line and an uppercase letter above each cluster compare the clusters through their estimated marginal means (Tukey). When the interaction is significant the results say so, because the difference between clusters then depends on the column.
- **Swap rows and columns** draws the columns as clusters and the labels as the series, and compares accordingly.
- Two-way ANOVA needs at least 2 values in every cell (cells may differ in size) and is for unpaired, continuous data: with Data type set to Ordinal it is refused, and values that Auto-detect takes for scores still run, with a note in the results that points to Each cluster separately for the rank tests. Residual normality and equal variances are reported but do not change the test. Repeated measures and three factors are not offered; Duncan and LSD are not available yet.
- The results sheet gets the ANOVA table, the comparisons within each cluster and, when asked for, the comparisons between clusters.

**Canvas size:** In Run Analysis → Figure, choose:

- **Fixed size** (default): the configured width and height, or the journal preset's.
- **Panel (width by groups):** every plot gets the same height and the same width per group (Narrow 0.5 in / Medium 0.7 in / Wide 0.9 in), so plots line up when you assemble a multi-panel figure at 100% scale.

**Y-axis:**

- **Fit brackets** (default): the y-axis extends up through the significance brackets to the next round tick. The image keeps its size; with many comparisons the bars get shorter.
- **Fit data (brackets above):** the y-axis is scaled so the tallest value fills about 80% of it (e.g. a maximum of 8 gives an axis to 10). Brackets start just above the data and may continue above the axis; the image grows taller instead of the bars getting shorter.

**Choose brackets…** (under Statistics) lets you untick individual comparisons. Like *Show "ns" labels*, this only hides brackets: p-values, multiple-comparison correction and the statistics table still include every comparison. The choice is kept with each figure but not saved as a global default, because group names change between datasets.

Brackets are stacked compactly: shorter comparisons sit lower, and comparisons that don't overlap share a row. Every selected comparison is always drawn. With many comparisons XSTARS shows a notice suggesting a taller figure, hiding `ns`, or comparing against a control. Hiding `ns` changes display only, not p-values or multiple-comparison correction. Exports keep the full canvas instead of tightly cropping it.

### 🧪 Experiment Presets

Built-in workflows for common lab assays — no manual calculation needed:

🔬 **Western Blot**

- Normalize band intensities → fold change
- Reference protein correction (e.g., GAPDH) per lane
- Multi-target labeled mode: one figure per protein, automatic reference normalization. The reference protein (GAPDH, β-actin, tubulin, …) is recognised by name and can be changed in the settings window
- **Replicates are** (from 1.8) says what the rows of the table are. It takes the place of **Paired** for WB; the order of the lanes and the number of membranes do not matter
  - **Independent samples** (default): every lane is a sample of its own, such as C C C T T T. Fold change is relative to the mean of the controls, with the same tests as in 1.7
  - **One experiment per row**: the lanes in a row belong to one independent experiment, such as one membrane, or one pass of A B C D on a membrane that holds three. Each row is divided by its own control (the control is 1 in every experiment) and the tests run on the log of the ratios, matched by row: GraphPad Prism's ratio paired t-test, or repeated-measures ANOVA on the logs. To show the control with error bars, choose **Divide each row by: The mean of the controls**; the P values stay the same. Those error bars also hold the differences between experiments (transfer, exposure)
  - The reference protein may be on another membrane, when the same samples were loaded in the same way. Keep the rows of all proteins in the same order
  - One sample loaded three times is one replicate, not three: average its lanes first

🧬 **qPCR**

- Accepts ΔCt or raw Ct input
- Automatic ΔΔCt → 2^(−ΔΔCt) fold change calculation
- Multi-gene labeled mode with reference gene normalization. The reference gene (GAPDH, ACTB, 18S, U6, …) is recognised by name and can be changed in the settings window

💊 **CCK-8 — Viability / Inhibition** (also MTT, CellTiter-Glo and similar)

- Blank subtraction → viability % or inhibition %
- Group comparison (Bar / Violin / Box / Line), dose-response curve, or both at once
- Concentrations are read from the column headers (`0.1uM`, `10 µM`, `5 µg/mL`); nM and µM can be mixed
- Optional IC50 with 95% CI (3-parameter logistic, top fixed at 100%, or log-linear interpolation). IC50 is where the curve crosses 50%; if it is never reached, XSTARS reports `>100` or `<0.1` instead of extrapolating. The 3PL fit also reports the curve's midpoint (relative IC50); both CIs are profile-likelihood intervals
- Optional box plot at each dose (5 or more wells per dose)

🧫 **ELISA**

- Standard curve fitting (4PL/linear)
- Sample concentration back-calculation. Samples outside the standards are shown as `<low` or `>high` instead of being extrapolated, and are left out of the statistics
- Supports manual parameter input for existing curves

🧪 **BCA protein loading** (Experiment Presets → More, from 1.8)

- Select the BSA standards, then the sample ODs: XSTARS fits the curve, back-calculates every sample and writes a loading table: how many µL of each sample, loading buffer, an optional reducing agent and diluent to mix so that every sample carries the same protein
- Load to a final concentration in a set volume (for example 2 µg/µL in 100 µL) or a mass per lane (for example 30 µg in 15 µL); standards in mg/mL or µg/mL; any buffer strength (5×, 4×, 6×) and diluent (PBS, RIPA, water)
- Samples too dilute to reach the target are flagged with the highest concentration they allow; one switch brings every sample to what the most dilute one allows
- A lab's habits are a **protocol file** (`.xstars-protocol.json`, settings only, no data): pick one from the list in the BCA window, or change its settings with Edit… for one run or as a new protocol. **Tools → Protocols** edits, imports, exports, copies and deletes them; [xstars-community](https://github.com/Frankkk1912/xstars-community) collects the ones users share. Results name the protocol and its short code so others can repeat the calculation ([format](docs/contract/protocol-file.md))

⚖️ **Loading control adjustment** (Experiment Presets → More, from 1.9)

- After the first blot, select its loading control signals (background-subtracted, not overexposed; one column per sample, one row per blot): XSTARS writes how many µL of each sample to load on the next gel, and the 1× loading buffer that brings every lane to the same volume
- Differences within 20% (one blot) or 10% (two or more) are left alone, because a correction carries the noise of the blot it comes from; a sample more than 2-fold off should have its protein measured again
- Optional: lanes of one pooled sample on the same blot, with the load as the column name (`5 µg`, `10 µg`, `20 µg`…). Signals are then read as µg, which also works when the loading control is close to saturation
- A whole group standing apart is reported: the treatment may have changed the loading control itself. The next blot is still normalized to its own loading control

🧫 **More presets** (Experiment Presets → More, from 1.8)

- **LDH cytotoxicity:** choose the spontaneous release (untreated cells) and maximum release (lysed cells) columns, and a medium blank if there is one. Cytotoxicity (%) = (sample − spontaneous) ÷ (maximum − spontaneous) × 100, with the means of the two release columns. The maximum release and blank columns are not plotted
- **Dual luciferase:** each column holds one group's wells, the firefly readings in the top half and the Renilla readings of the same wells, in the same order, in the bottom half (the layout of the WB reference protein). Each well's firefly ÷ Renilla is divided by the control's mean ratio, so the control is 1
- **Migration / invasion / colony formation:** Transwell cells per field or colonies per well, one column per group. Readout **Count** uses the values as entered, **% of control** divides by the control's mean, and **Wound closure** takes the wound areas (or widths) at 0 h in the top half of each column and the same wounds at the later time below: closure (%) = (A0 − At) ÷ A0 × 100

🔁 **Transform Data** (Tools → Transform Data; called Transform Only before 1.8)

- Runs a preset's data processing (fold change, ΔΔCt, viability %, …) and writes the processed values under the data, with statistics if you like, without a chart
- **Long → wide** (from 1.8): a table with one row per measurement (a group column and a value column, as plate readers, R and other software write it) becomes XSTARS's layout, one column per group. A second factor (time point, genotype) becomes the first column of a grouped chart, and an ID column (mouse, patient) keeps paired values on the same row
- **Wide → long** (from 1.8): the other way round, with an optional replicate number so the pairs can be rebuilt

### 🔬 Western Blot — Band quantification to fold change

![Western Blot Demo](assets/wb.gif)

### 💊 CCK-8 — Viability, dose-response curve & IC50

![CCK-8 Demo](assets/cck8.gif)

Group comparison · dose-response curve with IC50 · with box plots · inhibition %:

![CCK-8 figures](assets/cck8_figures.png)

### 🧫 ELISA — Standard curve fitting & concentration back-calculation

![ELISA Demo](assets/elisa.gif)

### 🎨 Figure Style, Size and Palette

Three controls, on the ribbon's **Figure** group and in the settings window:

| Control | Options |
| --------- | --------- |
| **🖌️ Style** | Tint (light fill) · Open (outline only) · Solid (filled) · optional Frame around the plot |
| **📐 Size** | Paper · Standard · Slides (text, lines and points scaled together) |
| **🎨 Palette** | XSTARS · Colorblind · Gray · NPG · Lancet · NEJM |

A choice is saved at once and used by the next Run Analysis and Quick Run. Figures made before 1.6 keep their own look when they are redrawn.

### 📤 Export

Save figures as **PNG**, **TIFF**, **SVG**, or **PDF** — with custom DPI up to 1200, ready for submission. 🎯

---

## 🚀 Quick Start

### Option A: 📥 Installer (Recommended — no Python needed)

1. Download `XSTARS_v1.8.1_Windows_Excel_Setup.exe` from [Releases](https://github.com/Frankkk1912/xstars/releases)
2. Run the installer — it sets up the Excel add-in automatically
3. Open Excel → you'll see the **XSTARS** tab in the ribbon
4. Select your data (with headers) → click **Run** 🎉

> 💡 **New to XSTARS?** Download `XSTARS_Templates_v1.8.1.xlsx` from the [latest release](https://github.com/Frankkk1912/xstars/releases/latest) for ready-to-run example datasets covering every chart type and experiment preset — just click Run on any sheet to see XSTARS in action.

### Option B: 📑 WPS Office Support (Windows)

XSTARS provides a standalone distribution for **Kingsoft WPS Spreadsheet**:

- **Official Support**: WPS 365 / 12.x 64-bit (Professional, Commercial, Enterprise, and Education editions).
- **Personal Edition**: Supported as Beta preview.
- **Offline & Secure**: Runs entirely on local loopback (`127.0.0.1`) without external network dependencies.
- See the [WPS Installation & User Guide](docs/wps-installation.md) for full setup instructions (`XSTARS_v1.8.1_Windows_WPS_Setup.exe`).

### macOS: 📦 Installer (Recommended — no Python needed)

On an Apple Silicon Mac, download `XSTARS_v1.8.1_macOS_Excel_Setup.pkg`, double-click it, and follow Installer. The per-user package includes Python 3.12, all dependencies, the Excel startup add-in, and the xlwings bridge—there is no Python environment or manual VBA import to prepare. See the [macOS Installer Guide](docs/macos-installer.md) for requirements, unsigned-package release options, and uninstall instructions. WPS for Mac is not supported.

#### macOS Developer Mode (source-debugging fallback)

For source development or debugging, the existing Python 3.10+ virtual-environment and RunPython workflow remains available. Follow the complete setup, permissions, and Ribbon reconstruction steps in the [macOS Developer-Mode Guide](docs/macos-developer-setup.md).

### Option C: 🛠️ Developer Setup (Python required)

```bash
git clone https://github.com/Frankkk1912/xstars.git
cd xstars
pip install -e ".[dev]"
xlwings addin install
```

`pip install -e ".[dev]"` includes the `excel` extra (xlwings and ttkbootstrap), pytest, and the installer test tools. Then open your `.xlsm` workbook and add the VBA callbacks — see [ribbon/README.md](ribbon/README.md).

### Install from PyPI (Python users)

The installers on [GitHub Releases](https://github.com/Frankkk1912/xstars/releases) are what almost everyone should use. They bundle Python and the spreadsheet add-in. Install from PyPI only when you want the statistics and plotting engine in your own Python environment:

```bash
pip install xstars
pip install "xstars[excel]"
```

`xstars` installs the stats and figure stack only. `xstars[excel]` adds xlwings and ttkbootstrap for the Excel/WPS UI. A short working example is in [README.pypi.md](README.pypi.md).

From 1.7.0, programs call XSTARS through `xstars.api` (stable within 1.x: `api.analyze(table, "wb", plot=False)`). See [the contract docs](docs/contract/README.md) for the public API, the data fingerprint saved figures carry, and the tests XLUMEN runs too.

A saved figure can be traced back to its data without Excel: `xstars verify figure.png workbook.xlsx` reports the sheet and range that hold the figure's table, and `--search FOLDER` finds the workbook ([details](docs/contract/verify.md)).

From 1.8.0, AI agents can call XSTARS as a tool through its MCP server: `pip install "xstars[mcp]"`, then add `xstars mcp` to Claude, Cursor or another MCP client. The agent gets XSTARS's test choice, P values, a Methods paragraph and the figure, instead of doing the maths itself. From 1.8.1 it can also work in your open Excel workbook, like the ribbon button, and `xstars mcp install` adds it to the Claude desktop app ([set-up and tools](docs/mcp.md)).

---

## 📋 Data Format

Organize data in **wide format** — each column is a group, each row is a replicate:

| Control | Treatment A | Treatment B |
|---------|-------------|-------------|
| 1.2     | 2.3         | 3.1         |
| 1.4     | 2.1         | 2.9         |
| 1.1     | 2.5         | 3.3         |

For multi-target experiments (WB/qPCR labeled mode), add a label column:

| Label  | Control | Treatment A | Treatment B |
|--------|---------|-------------|-------------|
| EGFR   | 1.2     | 2.3         | 3.1         |
| EGFR   | 1.4     | 2.1         | 2.9         |
| GAPDH  | 1.0     | 1.0         | 1.1         |
| GAPDH  | 1.1     | 0.9         | 1.0         |

The same layout makes a grouped chart for two factors (tick **Grouped Chart** in the settings): the first column is one factor, the other columns are the other, and rows with the same label are replicates. The labels can be numbers (days, doses); a first column of numbers is read as labels only while Grouped Chart is ticked:

| Time  | Control | Low | High |
|-------|---------|-----|------|
| Day 1 | 1.0     | 1.4 | 1.9  |
| Day 1 | 1.1     | 1.3 | 1.8  |
| Day 3 | 1.1     | 2.0 | 2.7  |
| Day 3 | 1.0     | 2.1 | 2.5  |

Select the range (including headers) → click Run. That's it. ✅

---

## ⚙️ Settings

All options are in a tabbed dialog:

| Tab | Options |
| ----- | --------- |
| **🧪 Preset** | Experiment type (WB / qPCR / CCK-8 / ELISA / LDH / dual luciferase / migration) and specific options |
| **📐 Statistics** | Data type, test, post-hoc, comparisons, paired, annotation format (stars, p-values or letters) |
| **⚡ Figure** | Chart type, data points, error bars, title, axis label, grouped chart |
| **🎨 Theme** | Style · Frame · Bracket feet · Size · Palette (also on the ribbon's Figure menus) |
| **📤 Export** | Output format, DPI, file path |

Settings persist across sessions in `~/.xstars/settings.json`. 💾

---

## 📌 Requirements

- 🪟 **Windows**: Microsoft Excel; Installer mode needs nothing else (the `.exe` bundles everything), Dev mode needs Python ≥ 3.10
- 🍎 **macOS installer mode**: Apple Silicon (`arm64`), macOS 14+, and Microsoft Excel for Mac 2016+; the `.pkg` includes Python and all runtime dependencies—see [docs/macos-installer.md](docs/macos-installer.md)
- 🍎 **macOS developer mode**: Microsoft Excel for Mac 2016+ and Python ≥ 3.10 for source debugging; see [docs/macos-developer-setup.md](docs/macos-developer-setup.md) (WPS for Mac is not supported)

---

## 🤝 Contributing

Issues and pull requests are welcome!

## 📄 License

[MIT](LICENSE) — free for academic and commercial use.

---

<p align="center">
  <sub>⭐ XSTARS — Excel-based Statistics Tool for Analysis, Rapid Significance · See the stars in your data.</sub>
</p>
