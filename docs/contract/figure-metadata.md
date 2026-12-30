# Figure metadata

From 1.7.0 every figure file XSTARS saves (dialog export, ribbon Export, WPS
export, `xstars.api.save_figure`) carries the data fingerprint and a
provenance record. So does the PNG of each picture XSTARS inserts into the
worksheet (the PNG text chunks below): Excel keeps it inside the workbook
(`xl/media/*.png`), and copying the picture out of Excel may or may not keep
it, depending on the app.

## Text block

```
xstars-data-sha256: <64 hex digits>
xstars-provenance: {"alpha":0.05,"analysis_version":"1.6",...}
```

The fingerprint line comes first and is left out when the table is unknown.
The provenance line is one line of ASCII JSON (non-ASCII escaped), keys
sorted. Readers search for `xstars-data-sha256\s*[:=]\s*([0-9a-f]{64})`, as
XLUMEN 0.5 already does.

## Where it goes

| Format | Place |
| --- | --- |
| PNG | text chunks `xstars-data-sha256` (hex only), `xstars-provenance` (JSON), `Description` (the block), `Software` |
| SVG | `<dc:description>` (the block) |
| PDF | Info `/Subject` (the block), `/Keywords` = `xstars-data-sha256=<hex>`, `/Creator` |
| TIFF | ImageDescription, tag 270 (the block) |
| JPEG | EXIF ImageDescription, tag 270 (the block), Software tag 305 |

## Provenance fields

| Key | Meaning |
| --- | --- |
| `generator`, `xstars_version` | `"XSTARS 1.7.0"`, `"1.7.0"` |
| `analysis_version` | the analysis rules the numbers follow |
| `preset` | `none`, `wb`, `qpcr`, `cck8`, `elisa`; from 1.8 `ldh`, `luciferase`, `migration`; `superplot` |
| `n_unit` | SuperPlot: `biological` |
| `tech_aggregate` | SuperPlot: `mean` or `median` |
| `superplot_test` | SuperPlot: `means` (average then the existing tests) or `nested` |
| `table_layout` | SuperPlot: `wide` or `long` |
| `group_column`, `bio_column`, `tech_column`, `value_column` | SuperPlot column names when known |
| `paired_by` | SuperPlot paired analyses: `bio` |
| `data_sha256`, `fingerprint_rule` | the fingerprint and `xstars-fp-1` (when known) |
| `source_workbook`, `source_sheet`, `source_range` | where the table was selected: workbook file name, sheet, A1 range (each only when known) |
| `test` | what ran, e.g. `One-way ANOVA + Dunnett` |
| `test_choice` | `auto` (XSTARS chose) or `user` (chosen in Statistics) |
| `auto_test`, `auto_reason` | what Auto runs on these data, and why when it is not the default |
| `data_type` | e.g. `Continuous (detected)` |
| `paired`, `comparisons`, `control_group`, `alpha` | the comparison setup |
| `wb_matched` | `true` when each row was tested as one experiment, on the log of the ratios (from 1.8); absent otherwise |
| `layout`, `grouped_stats`, `cluster_factor` | grouped charts only (from 1.8): `grouped`; `two_way` (two-way ANOVA) or `per_cluster` (each cluster on its own); the name of the label column |
| `figure`, `fit` | standard-curve figures only: `standard_curve` and the fit model |
| `survival_test`, `censor_code`, `time_unit` | survival figures: `logrank` or `gehan_breslow_wilcoxon`; event/censor coding; time unit when given |

Fields may be added in 1.x; none is removed or renamed.

## Where the data was

`source_sheet` and `source_range` are the selection the figure was drawn
from (`Sheet1`, `A1:C7`), so a reader knows where to look;
[verify.md](verify.md) checks that range first. A standard-curve figure names
the standards table, the sample figure the sample table.

`source_workbook` is the file name only, never a folder: a path can hold a
user name and travels with the figure. It is left out while the workbook has
never been saved, and Export Image writes the name the workbook has at that
moment, in Excel and in WPS. From `xstars.api`, pass `source_workbook=`,
`source_sheet=`, `source_range=` to `analyze` if the
table has such a place.

These fields are hints. The fingerprint alone decides whether a table is the
figure's data.

## Editable text

PDF and EPS embed TrueType fonts (`pdf.fonttype 42`) and SVG keeps `<text>`
elements (`svg.fonttype none`), so labels can be edited in Illustrator,
Inkscape or XLUMEN. A font that cannot be embedded as TrueType falls back
to the 1.6 output for that file. SVG names the font; a computer without it
shows a substitute.
