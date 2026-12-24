# Protocol file (`xstars-protocol`, version 1)

From XSTARS 1.8. A protocol file holds one lab's settings for one kind of
experiment, so the settings can be shared, published in a community library
and used again. It holds **settings only**: no data, no formulas, no code.
Opening one never runs anything.

The first kind is `bca-loading`: how a BCA (or Bradford) plate becomes a
protein loading table in the BCA tool (ribbon: Experiment Presets → More). Protocols for
other experiments can follow, each with its own `kind`. How figures look
(colours, fonts, sizes) is never part of a protocol.

Protocols are edited, imported, exported, copied and deleted in one window for
all kinds (ribbon: Tools → Protocols). The built-in one can only be saved as a
new protocol. An imported protocol appears in its tool's
protocol list next to the built-in one. Users share theirs in
[xstars-community](https://github.com/Frankkk1912/xstars-community).

## File

UTF-8 JSON, at most 64 KB, named `<name>.xstars-protocol.json`.

```json
{
  "format": "xstars-protocol",
  "version": 1,
  "kind": "bca-loading",
  "name": "BCA: 2 µg/µL in 100 µL, 5× buffer, PBS",
  "author": "XSTARS",
  "description": "Samples diluted 5x for the BCA assay; ...",
  "license": "CC0-1.0",
  "created_with": "XSTARS 1.8.0",
  "settings": { "...": "see below" }
}
```

| Key | Rule |
| --- | --- |
| `format` | always `"xstars-protocol"` |
| `version` | whole number ≥ 1; a reader refuses a version newer than it knows |
| `kind` | which settings follow; a reader refuses a kind it does not know |
| `name` | required, at most 80 characters |
| `author`, `license` | optional, at most 80 / 40 characters; license defaults to `CC0-1.0` |
| `description` | optional, at most 1000 characters |
| `created_with` | optional, informational |
| `settings` | object, rules per kind |

Readers skip keys they do not know (in the envelope or in `settings`) and
say which ones they skipped, so a file from a newer XSTARS of the same
version still opens. A value out of range refuses the **whole** file, because
these settings decide pipetting volumes.

## Protocol code

`xp1-` followed by the first 10 hex digits of the SHA-256 of
`{"kind": ..., "settings": ...}` written as compact JSON with sorted keys
(`separators=(",", ":")`, `ensure_ascii=False`). Whole-number settings
(`lanes`, `decimals`) are written as integers and every other number as a
float (`5.0`), so equal settings always give the same code, whatever the file
is called or who wrote it. Results sheets print the code next to the
protocol's name.

## Kind `bca-loading`

| Setting | Default | Allowed |
| --- | --- | --- |
| `standard_unit` | `"ug/uL"` | `"ug/uL"` (= mg/mL), `"ug/mL"`: unit of the standards' column headers |
| `fit_method` | `"auto"` | `auto`, `four_pl`, `three_pl`, `linear`, `log_linear_reg`, `interpolation` |
| `average` | `"concentration"` | `concentration` (back-calculate each well, then average), `od` (average the wells' OD, then back-calculate) |
| `dilution_factor` | `5.0` | 1–10000: how much samples were diluted for the assay |
| `target` | `"concentration"` | `concentration` (a final concentration in a set volume) or `mass` (µg per lane) |
| `final_concentration` | `2.0` | 0.001–100 µg/µL, target `concentration` |
| `total_volume` | `100.0` | 1–10000 µL of mix per sample, target `concentration` |
| `mass_per_lane` | `30.0` | 0.01–1000 µg, target `mass` |
| `lane_volume` | `15.0` | 0.1–1000 µL, target `mass`; `mass_per_lane / lane_volume` ≤ 100 |
| `lanes` | `1` | whole number 1–100, target `mass` |
| `match_lowest` | `false` | `true`: every sample at the highest concentration the most dilute one allows |
| `buffer_name` | `"Loading buffer"` | text, at most 40 characters |
| `buffer_strength` | `5.0` | 1.01–100 (5 means 5×) |
| `additive_name` | `""` | text, at most 40; empty means no additive (e.g. `"DTT"`) |
| `additive_strength` | `10.0` | 1.01–1000, used only with a name |
| `diluent_name` | `"PBS"` | text, at most 40 characters |
| `decimals` | `1` | whole number 0–3: decimals of the volumes |

Buffer and additive together must leave room for the sample. The reagent
names become column names, so the buffer and diluent names must not be empty,
and no two reagents may share a name or use one of the table's own column
words (Sample, Total, Protein, Assay, Stock, Note).

### What the table computes

For each sample column (rows are wells): each well's OD is back-calculated on
the standard curve (wells outside the standards are left out), the wells are
averaged, divided by the standard unit's factor (1000 for µg/mL) to get the
assay concentration in µg/µL, and multiplied by `dilution_factor` to get the
stock concentration. With volume *V* (`total_volume`, or `lane_volume ×
lanes`) and target *c*:

- loading buffer = *V* / `buffer_strength`; additive = *V* / `additive_strength`
- sample = *c* × *V* / stock
- diluent = *V* − sample − buffer − additive

A sample whose stock cannot reach *c* gets no volumes and a note with the
highest concentration it allows. With `match_lowest`, *c* is the lowest of
those highest concentrations, rounded down to 3 significant figures. Volumes are rounded
to `decimals`; the protein column is computed from the rounded sample volume.

## Checked by

`tests/test_protocol_file.py`, `tests/test_protein_loading.py` and
`tests/test_bca_dialog.py`.
