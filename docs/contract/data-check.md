# Data check

From 1.7.0 the Data Check tool looks over the selected table and lists groups
that may be the same numbers entered twice: a block pasted into the wrong
column, or a group typed in again with a constant added. It runs only when
asked; an analysis does not run it. The check only reports. It never changes
a value, a test or a P value, and a finding is a prompt to compare the table
with the lab record, not a verdict.

Rule set: `xstars-check-1` (`xstars/integrity.py`). The check reads the table
as selected; columns are groups, and a first column of names is left out.

## Findings

| Kind | Level | Meaning |
| --- | --- | --- |
| `identical` | warning | two groups hold the same values in the same rows |
| `reordered` | warning | the same values in another order |
| `offset` | warning | one group is another plus a constant, in every row |
| `scaled` | warning | one group is another times a constant, also when the product was rounded |
| `shared` | warning | three or more values are the same in the same rows |
| `shared` | warning or note | half of the smaller group (and three values) occurs in both groups, in any rows |
| `same rows` | warning | two rows hold the same values in every group (three groups or more) |
| `repeated` | note | one value occurs three times or more in a group |

Each finding has `kind`, `level`, `groups`, `text` (one English sentence) and
`rows` (1-based data rows, the header not counted).

## When a match counts

Coarse data repeat by chance, so the table is first sized up in levels: the
steps of its last decimal place that its range spans (0.431 to 0.835 with
three decimals is 405 levels).

- Whole-group findings (`identical`, `reordered`, `offset`, `scaled`) need 25
  levels and levels ^ values of at least 10,000. Below that, identical groups
  are still listed, as a note, and the others are not reported. Scores are
  the usual case.
- Single-value findings (`shared`, `same rows`, `repeated`) need 100 levels.
  Values shared in different rows are a warning from 1,000 levels and a note
  below.
- Constant groups, such as a control normalised to 1, are left out.
- Two values are the same when they differ by less than 1 part in 10^9.

On simulated clean data (2 to 6 groups, n = 3 to 6, 5,000 tables each)
warnings appeared on 0% of tables with three decimals, 0.14% with two and
0.04% with one. `validation/simulations` has a rerun and the share of planted
copies found.

## How to run it

- Excel and WPS: select the data with its header row, then XSTARS → Tools →
  Data Check. A message lists the findings and the status bar shows the
  summary. Nothing is written to the sheet.
- Python: `xstars.api.data_check(table)` returns the list of findings.

Running the check with every analysis is planned as an option in a later
advanced menu.

Test cases: `tests/data/integrity_cases.json`.
