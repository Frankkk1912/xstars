# Curve fits against GraphPad Prism

The CCK-8 IC50 curve and the ELISA standard curve, fitted by XSTARS and by
GraphPad Prism 11.2.0 for Mac on the same data (2026-12-05).

```bash
python validation/curves/make_data.py validation/curves
uv run --no-project --with openpyxl --with pandas python validation/curves/make_prism.py validation/curves validation/curves/prism
uv run python validation/curves/compare_prism.py validation/curves validation/curves/prism/raw validation/curves/prism_comparison.csv
```

| File | What it is |
| --- | --- |
| `ic50.csv` | `c1`-`c3`: viability (%) at eight doses, three wells each, X as log10 concentration (µM). `c1` falls to about 5 %, `c2` only to about 30 %, `c3` is steep and noisier. |
| `elisa.csv` | `e1`-`e2`: OD of eight standards, two wells each, the 0 standard included, and samples (rows without a concentration) to read off the curve. |
| `prism/curves.pzfx` | Generated. One XY table per data set. `prism/curves.xlsx` has the same tables in case Prism will not open the `.pzfx`. |
| `prism/analyses.csv` | The 14 fits run in Prism. |
| `prism/raw/` | Prism's fits, `<sheet>.json`, read out of the Prism project by `validation/prism_extract.py`: settings, every parameter with its SE and 95 % CI, goodness of fit and, for ELISA, the interpolated samples. |

`tests/test_validation.py` reruns the comparison with the test suite.

## Result

63 numbers agree, to 2e-8 relative or better:

| Fit | Compared | Largest relative difference |
| --- | --- | --- |
| IC50 3PL (top = 100), as Prism's relative fit: bottom, log midpoint, Hill slope, relative IC50 | 12 | 2e-8 |
| IC50 3PL, as Prism's absolute fit: IC50 (50 % crossing), bottom | 6 | 8e-9 |
| IC50 95 % CI, profile likelihood (Prism's default), absolute and relative | 12 | 5e-13 |
| ELISA 4PL with every standard: bottom, top, EC50, Hill slope | 8 | 8e-9 |
| ELISA samples read off the 4PL | 11 | 1.2e-8 |
| Sum of squares at the optimum | 8 | 8e-16 |
| IC50 again, in the fits with the default CI | 6 | 2e-9 |

Both programs run the least squares to the minimum. For `c3`, which falls
steeply between 3 and 10 µM, neither program gives a lower end for either
interval: held below 3 µM, the curve only fits as a step whose Hill slope
runs off, and the profile jumps over the threshold at the 3 µM dose instead
of crossing it. Prism shows `???`, XSTARS *not determined*; the comparison
counts that as agreement only when both leave the end out.

Shown without a check (`prism_comparison.csv`): Prism's symmetrical
(asymptotic) interval beside XSTARS's profile-likelihood one, 0.1 % to 2 %
apart, and ELISA fitted as XSTARS 1.5.0 did, without the 0 standards.

### Changed in XSTARS 1.5.1

1.5.0 differed from Prism's usual output in three ways; 1.5.1 follows Prism.
Figures made with 1.5.0 keep their results when they are rebuilt.

- **IC50 definition.** The IC50 is still where the curve crosses 50 %
  viability, Prism's *absolute IC50*. The curve's midpoint, which Prism's
  usual dose-response equation reports as the IC50, is now shown beside it
  as the *relative IC50*. They are equal only when the curve falls to 0 %:
  2.08 against 1.75 for `c1` (fitted bottom 9 %), 2.75 against 1.11 for `c2`
  (bottom 28 %), 4.50 against 4.33 for `c3` (bottom 6 %).
- **95 % CI of the IC50.** Now the profile-likelihood interval, Prism's
  default, for both IC50s: `c2` 2.17-3.54. 1.5.0 gave the asymptotic
  interval, 2.16-3.51, which Prism gives when *Symmetrical* is chosen.
- **ELISA 0 standard.** Now fitted with the other standards, as Prism does.
  1.5.0 left it out, which moved samples near the bottom of the curve:
  `e1` S1 18.0 against 16.1, `e2` S1 0.013 against 0.048; samples higher
  on the curve differed by 0.3 % to 3 %.

Not compared: the Auto choices (CCK-8 falls back to log-linear interpolation
when R² < 0.8; ELISA Auto picks the 4PL, 3PL or log-linear fit with the
highest R²) have no Prism equivalent. XSTARS's IC50 R² is computed on the
dose means; Prism's on every well.

## In Prism

1. Open `prism/curves.pzfx` (or paste each sheet of `prism/curves.xlsx` into
   a new XY table with replicate Y values; the ELISA samples go below the
   standards with an empty X).
2. For each row of `prism/analyses.csv`, select its data table and choose
   **Analyze → Nonlinear regression (curve fit)**:
   - **Model:** the equation family and equation in the row.
   - **Constrain:** the constraints in the row, as constants. For the
     absolute IC50, Top = 100 and Baseline = 0 make Prism's *Fifty* 50 %.
   - **Confidence:** the confidence intervals in the row.
   - **Fit:** convergence *Strict*, except for `c2 absolute default CI`,
     which keeps every Prism default. (The other default-CI fits were made
     with *Insert → Duplicate Current Sheet* from the fit of the same table,
     then *Asymmetrical (profile-likelihood) CI*; they keep *Strict*.)
   - Leave everything else as Prism has it. For the ELISA tables, Prism
     interpolates the samples with this equation family.
3. Save the project and read it out:

   ```bash
   python validation/prism_extract.py "<project>.prism" validation/curves/prism/raw
   ```
