# Data fingerprint, rule `xstars-fp-1`

A fingerprint names a table. XLUMEN computes it when it copies a table for
XSTARS; XSTARS computes it from the selection it analyzes and writes it into
the figures it saves. XLUMEN then finds which copy a chart came from.

The two only match if both sides reduce the table to the same text. Excel
keeps 15 significant digits and turns `"10"` into the number 10, while
XLUMEN 0.5 copied 17-digit `repr` values, so hashing the raw text never
matched. The rule rounds numbers to 10 significant digits, far above any
lab measurement's precision and safely below the 15 Excel keeps.

## Input

The table as selected: rows top to bottom, cells left to right, header row
first. For a labeled table the first column (protein or gene names) is
included. XSTARS hashes the whole selection, not one target.

## Canonical cell text

| Cell | Text |
| --- | --- |
| empty, `None`, NaN, ±infinity, blank text, `nan`/`NaT`/`<NA>` | `""` |
| number (int or float) | `%.10g` (C printf; Python `format(x, ".10g")`), `-0` written `0` |
| text that is a plain decimal number: `[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?` after trimming | as a number above (`"10"` → `10`, `"007"` → `7`, `"1e3"` → `1000`) |
| `True` / `False` | `TRUE` / `FALSE` |
| date or time | ISO 8601 (`2026-12-09T10:30:00`) |
| other text | Unicode NFC; each run of tabs, CR and LF becomes one space; leading and trailing spaces removed |

Text like `1,000` or `5%` stays text: Excel may turn it into a number, but
neither program writes such cells into a table the other reads.

`%.10g` examples: `12345.678901234567` → `12345.6789`, `0.30000000000000004`
→ `0.3`, `1e-7` → `1e-07`, `123456789012` → `1.23456789e+11`, `3.0` → `3`.

## Table text

1. Pad every row with `""` to the widest row.
2. Remove trailing rows whose cells are all `""`, then trailing columns
   whose cells are all `""`. Empty rows or columns inside the table stay.
3. Join cells with a tab and end every row with `\n` (also the last).

A table with no text left has no fingerprint.

## Hash

SHA-256 of the UTF-8 bytes, written as 64 lowercase hex digits.

## Copying text (XLUMEN)

XLUMEN should copy numbers as `%.10g` text too. Excel then holds exactly
the value both sides hash, so a value close to a rounding edge cannot round
one way in XLUMEN and the other way after Excel's 15-digit cut.

## Reference

`xstars/fingerprint.py` (plain Python, no numpy or pandas; XLUMEN may copy
it). Cases with hand-written canonical text: `xstars/contract/fingerprint_cases.json`.
