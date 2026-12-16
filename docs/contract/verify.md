# Verify figure: from a saved figure back to the workbook

From 1.7.0 a figure file can be traced back to its data without Excel.
`xstars.verify` reads the fingerprint and provenance a figure carries
([figure-metadata.md](figure-metadata.md)), reads a workbook's cells straight
from the file, recomputes fingerprints under rule `xstars-fp-1`
([data-fingerprint.md](data-fingerprint.md)) and reports the sheet and range
that hold the figure's table.

```bash
xstars verify figure.png workbook.xlsx       # is this the figure's data?
xstars verify figure.png --search ~/lab      # which workbook is it?
xstars verify figure.png                     # only show what the figure records
```

```python
from xstars import api

info = api.read_figure("figure.pdf")         # .fingerprint, .provenance
result = api.verify_figure("figure.pdf", "workbook.xlsx")
result.status, [str(m) for m in result.matches]   # "match", ["Sheet1!A1:C7"]
api.find_source("figure.pdf", "~/lab")       # list of results, matches first
```

## What it can and cannot tell

- A match means the cells hold the same table the figure was drawn from, to
  10 significant digits. It names the data, not the file: a copy or a
  renamed workbook matches too, and so does a second workbook with the same
  table.
- It is a way to find and re-check data, **not proof against tampering**.
  The record in a figure file is ordinary metadata that can be edited, and
  only the data is fingerprinted: the test and settings are recorded, not
  signed.
- Only the file XSTARS saved carries the record. A screenshot, a figure
  pasted into Word or PowerPoint and saved again, or a file re-exported by
  another program may have lost it.
- When the data changed, the result says so but cannot say which cell: the
  fingerprint is one value for the whole table.

## Statuses

| `status` | Meaning | CLI exit code |
| --- | --- | --- |
| `match` | `matches` lists every range holding the table (smallest range, A1 style) | 0 |
| `changed` | The workbook belongs to the figure (it holds a picture with the same fingerprint, or the figure names its file name and sheet) but no range holds the table now | 1 |
| `no_match` | Nothing ties the workbook to the figure | 1 |
| `no_fingerprint` | The figure file carries no fingerprint | 1 |
| `unsupported_rule` | The fingerprint uses a rule this version does not know | 1 |

A file that cannot be read raises `VerifyError` (CLI exit code 2).
`complete` is `False` when a sheet was too large to search in the time
allowed (`time_limit`, 10 s; 5 s per workbook in a folder search); pass
`sheet` and `cell_range` to check one range directly.

`--json` prints `{"figure": {...}, "results": [{"status", "workbook",
"matches": [{"sheet", "range"}], "pictures", "complete", "notes",
"figure"}]}`. Keys may be added in 1.x; none is removed or renamed.

## How a workbook is read

- `.xlsx` and `.xlsm` are read with the standard library (zip + XML); no
  Excel, no extra package. `.csv` and `.tsv` are read as one unnamed sheet.
  An old `.xls` file must be saved as `.xlsx` first.
- Cell values are the ones saved in the file. A formula counts with its last
  saved result, so a workbook written by a script and never opened in Excel
  or WPS may have none.
- Numbers in cells with a date or time format are read as dates, as Excel
  hands them to XSTARS. Error values (`#N/A`, `#DIV/0!`) count as empty.
- Pictures stored in the workbook (`xl/media/`) are read for their
  fingerprint: every picture XSTARS inserts carries one.

## How the range is found

1. The range the figure names (`source_sheet`, `source_range`) is checked.
2. Every rectangle of every sheet is tried, so a table that was moved, or a
   figure saved without a location, is found too. The first row of a
   selection must hold at least one cell; blank rows and columns at the
   bottom and right of a selection do not matter (the rule cuts them).

## Checked by

`tests/test_verify.py`: all five figure formats, moved and edited tables,
pictures inside the workbook, the reader against openpyxl on
`XSTARS_Templates.xlsx`, and the command line.
