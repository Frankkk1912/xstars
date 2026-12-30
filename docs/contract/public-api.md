# Public API (`xstars.api`), stable within 1.x

From 1.7.0 programs call XSTARS through `xstars.api`. Everything listed here
keeps working, with the same meaning, in every 1.x release. Other modules
and names starting with `_` may change in any release. Depend on
`xstars>=1.7,<2`.

```python
from xstars import api

result = api.analyze(table, "wb", plot=False)   # numbers only
for target in result.analyses:                  # one per protein (labeled)
    print(target.name, target.stats.method)
    print(target.stats_table)

result = api.analyze(table, "cck8")             # with figures
api.save_figure(result.figure, "viability.pdf")
```

## Functions

| Name | Promise |
| --- | --- |
| `analyze(table, preset="none", *, settings=None, plot=True, standards=None, **options) -> Result` | The Excel add-in's analysis for the same table and settings, without Excel. `preset="survival"` runs Kaplan–Meier survival analysis (see `analyze_survival`). |
| `analyze_survival(table, *, settings=None, plot=True, **options) -> Result` | Kaplan–Meier of a long Time/Event/Group table or a Prism survival table. Default test: log-rank. Multivariable Cox is not supported. |
| `data_check(table) -> list` | Groups or values that may have been entered twice ([data-check.md](data-check.md)); each finding has `kind`, `level`, `groups`, `text`, `rows`. Runs no statistics. |
| `fingerprint(table) -> str` | Data fingerprint, rule `xstars-fp-1` ([data-fingerprint.md](data-fingerprint.md)). |
| `save_figure(figure, path, dpi=300)` | Saves like the add-in: metadata ([figure-metadata.md](figure-metadata.md)) and editable text. |
| `read_figure(path) -> FigureInfo` | The fingerprint and provenance a saved figure carries: `fingerprint` (`""` if none), `rule`, `provenance`, `source_workbook`, `source_sheet`, `source_range`. |
| `verify_figure(figure, workbook, *, sheet=None, cell_range=None, time_limit=10.0) -> VerifyResult` | Whether the workbook file holds the figure's table, and where ([verify.md](verify.md)): `status`, `ok`, `matches` (each `sheet`, `range`), `pictures`, `complete`, `notes`, `figure`, `describe()`, `to_dict()`. Excel is not needed. |
| `find_source(figure, folder, *, recursive=True, time_limit=5.0) -> list[VerifyResult]` | The workbooks under a folder with status `match` (first) or `changed`. |
| `VerifyError` | Raised when a figure or workbook file cannot be read (a `ValueError`). |
| `loading_table(standards, samples, protocol=None, *, fit_method=None) -> DataFrame` | From 1.8. The BCA tool's protein loading table: standards (concentration headers, OD rows) and samples (sample names, one OD row per well); `protocol` is a `ProtocolFile`, a settings mapping ([protocol-file.md](protocol-file.md)) or `None` for the built-in one. `attrs` holds `protocol_code`, `aim`, `notes`, `fit_method`. |
| `read_protocol(path_or_text) -> ProtocolFile` | From 1.8. Reads a protocol file ([protocol-file.md](protocol-file.md)): `kind`, `name`, `settings`, `author`, `description`, `license`, `code()`, `skipped`. Raises `ValueError` for a file it refuses. |
| `make_settings(settings=None, **options) -> PrismConfig` | Settings from built-in defaults (never the user's saved Excel settings). |
| `version() -> str` | Installed XSTARS version. |
| `API_VERSION`, `ANALYSIS_VERSION`, `FINGERPRINT_RULE`, `PRESETS` | Constants. |

### `analyze` arguments

- `table`: a pandas DataFrame (columns are groups), tab-separated text, or
  rows of cells with the header row first: whatever a user would select in
  Excel. A mostly non-numeric first column makes WB and qPCR tables
  *labeled*: one analysis per target against the reference (the last
  protein or gene, or `preset_reference_protein` / `preset_reference_gene`).
  From 1.8, `grouped_chart=True` reads the same layout as two factors (the
  first column is the row factor, rows with the same label are replicates)
  and returns one analysis for the whole table, drawn as a grouped chart.
- `preset`: `"none"`, `"wb"`, `"qpcr"`, `"cck8"`, `"elisa"` and, from 1.8,
  `"ldh"`, `"luciferase"`, `"migration"`. `"superplot"` reads a nested
  IF/IHC table (wide: group row, biological-replicate row, technical
  measurements; or long Group / Bio / Value). Technical measurements are
  averaged per biological replicate unless `preset_superplot_test="nested"`.
  Each group needs at least 3 biological replicates. The user's table is
  not rewritten. `"survival"` reads a long Time / Event / Group table (the
  MCP format) or a Prism survival wide table. Multivariable Cox is not
  supported.
- `standards` (ELISA only): concentrations as the header row, OD rows below.
- `plot=False`: no figures are drawn; every number is the same.
- `settings` / `**options`: `PrismConfig` field names. Enum fields take the
  value text, e.g. `stats_method="welch"`. As in the Excel dialog, an empty
  control is guessed from the group names (Control, DMSO, siNC, 对照…, else
  the first group) and a CCK-8 blank from Blank-like names. For LDH the
  spontaneous release (Spontaneous, Low, 自发…), the maximum release (Max,
  Lysis, 最大…) and the blank are guessed the same way.
- CCK-8 and LDH: a Blank or background column needs at least 1 valid value.
  Compared treatment groups, controls, and LDH spontaneous and maximum
  release columns still need at least 3. Other presets still need at least
  3 values in every column. Tables that already succeeded keep the same
  numbers.

Option names promised in 1.x:

- Statistics: `paired`, `stats_method`, `data_type`, `posthoc`,
  `comparisons`, `control_group`, `alpha`
- Presets: `preset_control_group`, `preset_has_reference`,
  `preset_reference_protein`, `preset_reference_gene`, `preset_input_format`,
  `preset_blank_group`, `preset_readout`, `preset_dose_figure`,
  `preset_fit_ic50`, `preset_elisa_fit_method`; from 1.8 `preset_max_group`
  (LDH maximum release column) and `preset_count_readout` (`"count"`,
  `"relative"`, `"closure"`), and for WB `preset_wb_matched` (each row is one
  experiment, tested on the log of the ratios) with `preset_wb_normalize`
  (`"each_row"`, `"control_mean"`); SuperPlot
  `preset_tech_aggregate` (`"mean"`, `"median"`), `preset_superplot_test`
  (`"means"`, `"nested"`), `preset_superplot_bars` (default true), and optional long-table
  column names `preset_group_column`, `preset_bio_column`,
  `preset_tech_column`, `preset_value_column`; migration
  `preset_aggregate_by_sample` (default false: one n per row)
- Figure: `chart_type`, `error_bar`, `title`, `x_label`, `y_label`,
  `figure_style`, `figure_size`, `frame`, `journal_palette`, `show_ns`,
  `bracket_feet`, `annotation_format`, `hidden_comparisons`
- Grouped chart (from 1.8): `grouped_chart`, `grouped_stats` (`"auto"`,
  `"two_way"`, `"per_cluster"`; Auto is per cluster for WB and qPCR, two-way
  otherwise), `swap_factors`, `cluster_letters`
- Source record: `source_workbook`, `source_sheet`, `source_range`

`annotation_format` takes `"stars"`, `"scientific"` and, from 1.8,
`"letters"`.

Other `PrismConfig` fields are accepted but may change.

## Results

`Result`: `preset`, `fingerprint`, `labeled`, `analyses` (list of
`Analysis`), `extra_figures` (`"dose_response_figure"`,
`"standard_curve_figure"`), `standard_curve` (ELISA fit), `dose_response`
(CCK-8 fit, from 1.8; `None` unless a curve or IC50 was asked for: a dict
with `ic50`, `ic50_text`, `ic50_95ci`, `unit`, `method`, `r_squared` and, for
the 3PL fit, `relative_ic50`, `relative_ic50_95ci`, `bottom`, `top`, `hill`;
`ic50` is `None` when the tested doses do not reach 50 %), `target(name)`, and
for a single analysis the shortcuts `data`, `stats`, `stats_table`,
`figure`, `settings`.

`Analysis`: `name` (target, or `""`), `data` (after the preset's transform:
fold change, % viability, concentration), `stats` (`StatsResult`),
`stats_table` (Group A, Group B, Test, Statistic, p-value, Significance),
`summary` (the Statistics rows written to Excel), `figure` (matplotlib
Figure or None), `settings` (all settings used, preset defaults filled in;
what a redraw needs), `provenance`.

`StatsResult` fields promised: `method`, `selection` (`"Auto"`/`"User"`),
`auto_method`, `decision_path`, `omnibus_test`, `omnibus_statistic`,
`omnibus_p`, `pairs` (each `group_a`, `group_b`, `test_name`, `statistic`,
`p_value`, `stars`), `control_group`, `summary`, `to_dataframe()`.

From 1.8, `letters` (group name to letter, `{}` unless the letters format
is chosen) and `grouped` (`None` unless the table was analysed as a grouped
chart). `grouped` has `mode` (`"two_way"` or `"per_cluster"`),
`cluster_factor`, `series_factor`, `clusters`, `series`, `within` (per
cluster: `name`, `pairs`, `letters`), `effects` and `residual` (two-way
only; each `source`, `ss`, `df`, `ms`, `f`, `p`, `partial_eta2`), `between`
(pairs of clusters, when `cluster_letters` is on), `between_letters`,
`anova_table()`, `within_table()` and `between_table()`. For a grouped
chart `pairs` is empty: the comparisons are in `grouped.within`, and
`to_dataframe()` lists them with the cluster in the first column.

## What may change in 1.x

- Numbers, only with a new `ANALYSIS_VERSION`, announced in the release
  notes; the contract cases are regenerated in that release.
- How figures look (the look is versioned separately).
- New functions, arguments with defaults, result fields and provenance keys.

## Checked by

`xstars/contract/analysis_cases.json`: fixed tables for every preset and the
numbers `analyze` must return. From analysis rules 1.8 an analysis in a
case may also carry `letters` and `grouped` (ANOVA table, comparisons and
letters per cluster and between clusters); a checker that does not know
these keys can skip them. Closed-form statistics must agree within 1e-9
(relative); cases built on an iterative curve fit (ELISA) carry their own
tolerance of 1e-6, as fits differ slightly between platforms. `python -m xstars.contract` runs them against
the installed package.
