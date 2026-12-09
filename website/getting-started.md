# Getting started

## Data Format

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

## Settings

All options are in a tabbed dialog:

| Tab | Options |
| ----- | --------- |
| **🧪 Preset** | Experiment type (WB / qPCR / CCK-8 / ELISA) and specific options |
| **📐 Statistics** | Data type, test, post-hoc, comparisons, paired, annotation format |
| **⚡ Figure** | Chart type, data points, error bars, title, axis label |
| **🎨 Theme** | Style · Frame · Bracket feet · Size · Palette (also on the ribbon's Figure menus) |
| **📤 Export** | Output format, DPI, file path |

Settings persist across sessions in `~/.xstars/settings.json`. 💾
