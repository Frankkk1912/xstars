---
hide: [navigation, toc]
---

# XSTARS { .xs-hero-title }

<p class="xs-tagline">Publication-quality figures with the right statistics, in one click, inside Excel.</p>

<p class="xs-sub">A free add-in for Excel and WPS. Select your data, click Run, and get a journal-ready chart with significance brackets, without leaving your spreadsheet.</p>

[Download installer :material-download:](https://github.com/Frankkk1912/xstars/releases/latest){ .md-button .md-button--primary }
[Install guide](install.md){ .md-button }
[Watch the demo :material-youtube:](https://youtu.be/RYQnUziHH7Q){ .md-button }

<p class="xs-sub">Installers for Windows (Excel or WPS) and macOS, plus an example workbook, on every <a href="https://github.com/Frankkk1912/xstars/releases/latest">release</a>. Python: <code>pip install xstars</code></p>

![Quick Run: one click, instant figure](assets/quick_run.gif){ .xs-shot }

<div class="grid cards" markdown>

-   :material-swap-horizontal-bold:{ .lg } **Zero switching**

    ---

    Select data in Excel, click, and the figure appears in Excel. Your data never leaves the workbook.

-   :material-brain:{ .lg } **Zero barrier**

    ---

    XSTARS picks a robust test, finds your control group and draws the significance brackets. You don't have to choose, but you can.

-   :material-currency-usd-off:{ .lg } **Zero cost**

    ---

    Free and open source (MIT). One installer for Windows or macOS, no Python and no license fees.

</div>

## Built for the experiments you run every week

<div class="grid cards" markdown>

-   **:material-test-tube: Western blot and qPCR**

    Reference-protein or reference-gene normalization, fold change and ΔΔCt, one figure per target.

-   **:material-flask: CCK-8 and ELISA**

    Viability, dose-response curves with IC50 and 95 % CI, 4PL standard curves and back-calculated concentrations.

-   **:material-chart-bar: Bar, violin, box and line**

    Data points, paired lines, SEM, SD or 95 % CI, three styles, three sizes and six journal palettes.

-   **:material-export: Ready to submit**

    PNG, TIFF, SVG or PDF up to 1200 DPI.

</div>

[See the presets](presets.md){ .md-button }

## Checked against R and GraphPad Prism

Every test XSTARS runs was compared on the same data with R 4.5 and GraphPad Prism 11.2: 401 p-values against R, 431 against Prism and 63 curve-fit parameters, all in agreement. The data and scripts are public so you can check them yourself.

[How it was validated](validation.md){ .md-button }

## XSTARS compared

| | XSTARS | GraphPad Prism | R / Python |
| --- | :---: | :---: | :---: |
| Price | Free | ~$300–600 / year | Free |
| Works inside Excel | ✅ | ❌ | ❌ |
| No coding | ✅ | ✅ | ❌ |
| Picks the test for you | ✅ | ❌ | ❌ |
| Significance brackets | Automatic | Manual | Code |
| Lab presets (WB, qPCR, CCK-8, ELISA) | ✅ | ❌ | Build your own |
| Time to learn | Minutes | Hours | Weeks |

XSTARS is not trying to replace Prism for everything. It covers the most common case: the experiment is done, the numbers are in Excel, and you need a correct, good-looking figure now.
