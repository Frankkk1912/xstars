# Experiment presets

Built-in workflows for common lab assays — no manual calculation needed:

🔬 **Western Blot**

- Normalize band intensities → fold change
- Reference protein correction (e.g., GAPDH) per lane
- Multi-target labeled mode: one figure per protein, automatic reference normalization. The reference protein (GAPDH, β-actin, tubulin, …) is recognised by name and can be changed in the settings window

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

## Western Blot — Band quantification to fold change

![Western Blot Demo](assets/wb.gif)

## CCK-8 — Viability, dose-response curve & IC50

![CCK-8 Demo](assets/cck8.gif)

Group comparison · dose-response curve with IC50 · with box plots · inhibition %:

![CCK-8 figures](assets/cck8_figures.png)

## ELISA — Standard curve fitting & concentration back-calculation

![ELISA Demo](assets/elisa.gif)
