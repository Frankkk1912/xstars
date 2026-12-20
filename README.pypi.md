# XSTARS

Excel and WPS statistics and publication figures for wet-lab assays: Western blot (WB), qPCR, CCK-8, and ELISA. XSTARS picks a statistical test, draws significance brackets, and saves a journal-style figure.

This is not the astronomy code [XSTAR](https://heasarc.gsfc.nasa.gov/xstar/xstar.html).

Most people should not install from PyPI. Download the Windows, macOS, or WPS installer from [GitHub Releases](https://github.com/Frankkk1912/xstars/releases). Those packages bundle Python and the spreadsheet add-in. No separate Python environment is required.

## Install from PyPI

Python users who want the statistics and plotting engine:

```bash
pip install xstars
```

That install is pandas, numpy, scipy, scikit-posthocs, matplotlib, seaborn, and Pillow. It does not install Excel or the settings dialogs.

The Excel/WPS UI (xlwings and ttkbootstrap) is an optional extra:

```bash
pip install "xstars[excel]"
```

`xstars[excel]` is for Windows and macOS spreadsheet hosts. The core package imports without xlwings, ttkbootstrap, or tkinter.

## Example

```python
import pandas as pd

from xstars import api

df = pd.DataFrame(
    {
        "Control": [1.1, 1.2, 1.0, 1.3, 1.15, 1.25],
        "Treatment": [2.1, 2.4, 1.9, 2.2, 2.0, 2.3],
    }
)
result = api.analyze(df, title="Treatment vs control", y_label="Signal")
print(result.stats_table)
api.save_figure(result.figure, "xstars_figure.pdf")
```

`xstars.api` is the public interface, stable within 1.x (from 1.7.0): pass a
table, pick a preset (`"wb"`, `"qpcr"`, `"cck8"`, `"elisa"`), and use
`plot=False` for numbers only. Saved figures carry a data fingerprint and
how they were made, and PDF/SVG text stays editable. Details:
[docs/contract/public-api.md](https://github.com/Frankkk1912/xstars/blob/main/docs/contract/public-api.md).
Depend on `xstars>=1.7,<2`.

A saved figure can be traced back to its data without Excel:

```bash
xstars verify figure.png workbook.xlsx    # which sheet and range hold its table
xstars verify figure.png --search ~/lab   # which workbook it came from
```

AI agents can call XSTARS through its MCP server (Python 3.11+):

```bash
pip install "xstars[mcp]"
xstars mcp --check     # then add `xstars mcp` to your MCP client
```

Set-up and tools: https://github.com/Frankkk1912/xstars/blob/main/docs/mcp.md

## Links

- Source and full documentation: https://github.com/Frankkk1912/xstars
- 中文文档: https://github.com/Frankkk1912/xstars/blob/main/README.zh-CN.md
- Installers: https://github.com/Frankkk1912/xstars/releases
- Issues: https://github.com/Frankkk1912/xstars/issues
