# Data check

From 1.7.0 XSTARS looks over the selected table before any statistics and
lists groups that may be the same numbers entered twice: a block pasted into
the wrong column, or a group typed in again with a constant added. The check
only reports. It never changes a value, a test or a P value, and a finding is
a prompt to compare the table with the lab record, not a verdict.

Rule set: `xstars-check-1` (`xstars/integrity.py`). The check reads the table
as selected, before the preset's transform; columns are groups.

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
0.04% with one.

## Where it shows

- Result sheet: a `Data check` row under the Statistics summary, then one row
  per finding. Clean data read `No repeated groups or values found`.
- Status bar: `Data check: 1 warning` is added when there are findings.
- Settings window: one line under Detected Data when there are findings.
- Figure files: provenance key `data_check` with `rule`, `warnings`, `notes`
  ([figure-metadata.md](figure-metadata.md)).
- `xstars.api`: `Result.data_check`, the list of findings.

Test cases: `tests/data/integrity_cases.json`.
