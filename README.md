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
| 🧠 **Zero Barrier** | Auto-detects normality & variance → picks the right test → draws significance brackets. You don't choose |
| 💰 **Zero Cost** | Free and open-source. One installer, no Python required, no license fees |

---

## 🎬 Demo

### ⚡ Quick Run — One click, instant figure

Quick Run repeats the last analysis you ran from the settings window, with the same preset, control, blank and reference. Set up the first plate of a series once, then each of the others takes one click.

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
| **🧪 Experiment presets** | ✅ WB, qPCR, CCK-8, ELISA | ❌ | ❌ Build your own |
| **🎨 Journal-matched themes** | ✅ 1,500+ style combinations | ⚠️ Limited | ❌ Code required |
| **⏱️ Learning time** | 🟢 Minutes | 🟡 Hours | 🔴 Weeks |

> 💬 XSTARS is not trying to replace Prism for every use case. It focuses on the **most common lab scenario**: you finished an experiment, your data is in Excel, and you need a publication-quality figure with correct statistics — fast.

---

## 🧰 Features

### 📊 Chart Types

- **Bar + Scatter** — Mean bars with error bars (SEM / SD / 95% CI) and individual data points
- **Violin** — Distribution shape with optional scatter overlay
- **Line** — Group means connected by lines

### 🤖 Automatic Statistical Testing

No more guessing which test to use. XSTARS runs a decision tree on your data:

```
For each group: Shapiro-Wilk normality test
       ↓
Across groups: Levene's test for equal variance
       ↓
Auto-select the appropriate test:
```

| Condition | 2 Groups | ≥ 3 Groups |
| ----------- | ---------- | ------------ |
| Normal + Equal variance | t-test | ANOVA + Tukey HSD |
| Normal + Unequal variance | Welch's t-test | Welch's ANOVA + Games-Howell |
| Non-normal | Mann–Whitney U | Kruskal–Wallis + Dunn |
| Paired (normal) | Paired t-test | — |
| Paired (non-normal) | Wilcoxon signed-rank | — |

Significance brackets (`*`, `**`, `***`, `****`, or exact p-values) are drawn automatically. ✨

**Canvas size:** In Run Analysis → Figure, choose:

- **Fixed size** (default): the configured width and height, or the journal preset's.
- **Panel (width by groups):** every plot gets the same height and the same width per group (Narrow 0.5 in / Medium 0.7 in / Wide 0.9 in), so plots line up when you assemble a multi-panel figure at 100% scale.

**Y-axis:**

- **Fit brackets** (default): the y-axis extends up through the significance brackets to the next round tick. The image keeps its size; with many comparisons the bars get shorter.
- **Fit data (brackets above):** the y-axis is scaled so the tallest value fills about 80% of it (e.g. a maximum of 8 gives an axis to 10). Brackets start just above the data and may continue above the axis; the image grows taller instead of the bars getting shorter.

**Choose brackets…** (under Comparison Mode) lets you untick individual comparisons. Like *Show "ns" labels*, this only hides brackets: p-values, multiple-comparison correction and the statistics table still include every comparison. The choice is kept with each figure but not saved as a global default, because group names change between datasets.

Brackets are stacked compactly: shorter comparisons sit lower, and comparisons that don't overlap share a row. Every selected comparison is always drawn. With many comparisons XSTARS shows a notice suggesting a taller figure, hiding `ns`, or comparing against a control. Hiding `ns` changes display only, not p-values or multiple-comparison correction. Exports keep the full canvas instead of tightly cropping it.

> ⚠️ **Small samples (N < 5):** Normality tests are unreliable at very small N — XSTARS skips the test and assumes normality.

### 🧪 Experiment Presets

Built-in workflows for common lab assays — no manual calculation needed:

🔬 **Western Blot**

- Normalize band intensities → fold change
- Reference protein correction (e.g., GAPDH) per lane
- Multi-target labeled mode: one figure per protein, automatic reference normalization. The reference protein (GAPDH, β-actin, tubulin, …) is recognised by name and can be changed in the settings window

🧬 **qPCR (ΔΔCt)**

- Accepts ΔCt or raw Ct input
- Automatic ΔΔCt → 2^(−ΔΔCt) fold change calculation
- Multi-gene labeled mode with reference gene normalization. The reference gene (GAPDH, ACTB, 18S, U6, …) is recognised by name and can be changed in the settings window

💊 **CCK-8 — Viability / Inhibition** (also MTT, CellTiter-Glo and similar)

- Blank subtraction → viability % or inhibition %
- Group comparison (Bar + Scatter / Violin / Line), dose-response curve, or both at once
- Concentrations are read from the column headers (`0.1uM`, `10 µM`, `5 µg/mL`); nM and µM can be mixed
- Optional IC50 with 95% CI (3-parameter logistic, top fixed at 100%, or log-linear interpolation). IC50 is where the curve crosses 50%; if it is never reached, XSTARS reports `>100` or `<0.1` instead of extrapolating
- Optional box plot at each dose (5 or more wells per dose)

🧫 **ELISA**

- Standard curve fitting (4PL/linear)
- Sample concentration back-calculation. Samples outside the standards are shown as `<low` or `>high` instead of being extrapolated, and are left out of the statistics
- Supports manual parameter input for existing curves

### 🔬 Western Blot — Band quantification to fold change

![Western Blot Demo](assets/wb.gif)

### 💊 CCK-8 — Viability, dose-response curve & IC50

![CCK-8 Demo](assets/cck8.gif)

Group comparison · dose-response curve with IC50 · with box plots · inhibition %:

![CCK-8 figures](assets/cck8_figures.png)

### 🧫 ELISA — Standard curve fitting & concentration back-calculation

![ELISA Demo](assets/elisa.gif)

### 🎨 Journal-Ready Theme System

Four independent controls — **1,500+ style combinations** to match any journal, any aesthetic:

| Control | Options |
| --------- | --------- |
| **🖌️ Base Theme** | Classic · B&W · Minimal · Dark |
| **📐 Layout** | Journal typography presets — Nature · Science · Cell · Lancet · NEJM · JAMA · BMJ (figure width, font, size) |
| **🎨 Palette** | Journal-inspired color palettes (ggsci-style) |
| **💧 Color Style** | Pastel · Deep · Vibrant · Muted · Colorblind-safe |

1,500+ figure styles — Mix Base Theme × Layout × Palette × Color Style to match any journal, any aesthetic, any preference.

### 📤 Export

Save figures as **PNG**, **TIFF**, **SVG**, or **PDF** — with custom DPI up to 1200, ready for submission. 🎯

---

## 🚀 Quick Start

### Option A: 📥 Installer (Recommended — no Python needed)

1. Download `XSTARS_Setup.exe` from [Releases](https://github.com/Frankkk1912/xstars/releases)
2. Run the installer — it sets up the Excel add-in automatically
3. Open Excel → you'll see the **XSTARS** tab in the ribbon
4. Select your data (with headers) → click **Run** 🎉

> 💡 **New to XSTARS?** Open `XSTARS_Templates.xlsx` (included in the installer) for ready-to-run example datasets covering every chart type and experiment preset — just click Run on any sheet to see XSTARS in action.

### Option B: 📑 WPS Office Support (Windows)

XSTARS provides a standalone distribution for **Kingsoft WPS Spreadsheet**:

- **Official Support**: WPS 365 / 12.x 64-bit (Professional, Commercial, Enterprise, and Education editions).
- **Personal Edition**: Supported as Beta preview.
- **Offline & Secure**: Runs entirely on local loopback (`127.0.0.1`) without external network dependencies.
- See the [WPS Installation & User Guide](docs/wps-installation.md) for full setup instructions (`XSTARS_WPS_Setup.exe`).

### macOS: 📦 Installer (Recommended — no Python needed)

On an Apple Silicon Mac, download `XSTARS_MacOS_Setup_v1.4.5.pkg`, double-click it, and follow Installer. The per-user package includes Python 3.12, all dependencies, the Excel startup add-in, and the xlwings bridge—there is no Python environment or manual VBA import to prepare. See the [macOS Installer Guide](docs/macos-installer.md) for requirements, unsigned-package release options, and uninstall instructions. WPS for Mac is not supported.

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

Select the range (including headers) → click Run. That's it. ✅

---

## ⚙️ Settings

All options are in a tabbed dialog:

| Tab | Options |
| ----- | --------- |
| **⚡ General** | Chart type, error bars, data points, paired mode, annotation format, comparison mode |
| **🎨 Theme** | Base Theme · Layout · Palette · Color Style (each independently adjustable from the ribbon) |
| **🧪 Preset** | Experiment type (WB / qPCR / CCK-8 / ELISA) and specific options |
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
