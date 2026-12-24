# XSTARS for AI agents (MCP server)

`xstars mcp` lets an AI agent (Claude, Cursor, any MCP client) call XSTARS
as a tool instead of doing the statistics itself. Same table and settings,
same numbers as the Excel and WPS add-ins, every time, with a Methods
paragraph and a record of how the figure was made.

It runs on your computer over stdio. It reads only the files the agent points
it at, writes only the figure files it is asked to save, and never goes
online.

## Install

Comes with the XSTARS release after 1.7.0 and needs Python 3.11 or newer.

```bash
pip install "xstars[mcp]"
xstars mcp --check        # lists the tools and exits
```

Or let [uv](https://docs.astral.sh/uv/) manage it, with nothing installed
by hand:

```bash
uvx --python 3.12 --from "xstars[mcp]" xstars mcp --check
```

## Connect a client

**Claude Code**

```bash
claude mcp add xstars -- uvx --python 3.12 --from "xstars[mcp]" xstars mcp
```

**Claude Desktop, Cursor and other clients** (the `mcpServers` block of the
client's MCP config file):

```json
{
  "mcpServers": {
    "xstars": {
      "command": "uvx",
      "args": ["--python", "3.12", "--from", "xstars[mcp]", "xstars", "mcp"]
    }
  }
}
```

With `pip install` instead, use the full path of the `xstars` command
(`which xstars`, or `where xstars` on Windows) as `command` and `["mcp"]` as
`args`.

## Tools

| Tool | What it does |
| --- | --- |
| `list_presets` | Version, each preset's table layout with an example, every setting and its allowed values. |
| `analyze` | One experiment: preset processing (WB, qPCR, CCK-8, ELISA or plain groups), the test XSTARS chooses, every comparison with its P value, n / mean / SD / SEM per group, processed data, a Methods paragraph, a legend line, warnings. Shows the figure to the agent and, with `figure_path`, saves it. |
| `redraw` | New look for a stored analysis (chart type, labels, palette, size ...). Statistics are not rerun; settings that would change them are refused. |
| `data_check` | Groups or values that look entered twice. Runs no statistics. |
| `read_figure` | The fingerprint and record a saved XSTARS figure carries. |
| `verify_figure` | Whether a workbook still holds the table a figure was drawn from, and where. |
| `find_source` | The workbooks in a folder that hold a figure's data. |

Tables go in as rows (header row of group names first) or as a file:
`.xlsx`, `.xlsm`, `.csv` or `.tsv`, with `sheet` and an A1 `cell_range`. A
figure made from a file records the file name, sheet and range, so
`verify_figure` can find the data again later.

Settings are the option names of the public API
([contract/public-api.md](contract/public-api.md)). Defaults are XSTARS's
built-in ones, never the settings saved in your Excel, so every computer
gives the same result.

## What the server tells the agent

The server's instructions ask the agent to:

- treat n as independent biological replicates, not cells, fields, wells or
  technical repeats, and ask you when it cannot tell;
- analyse all groups of an experiment in one call, never as a series of
  two-group tests;
- leave the test on Auto unless you planned another one before seeing the
  data or a warning about the spread of the groups names another, and never
  switch tests after seeing P values;
- pass on every warning.

Results back that up: a test set by hand is marked `"chosen_by": "User"`
with what Auto would have run, there is no "no correction" option for 3 or
more groups, and possible duplicate entries come back as warnings.

From 1.8.1 two more warnings look at the design, never at P values: a control
column that is 1 (or 100) in every row, which suggests that each row was
divided by its own control and needs a paired test; and a small group that
varies much more than the others, where Welch's test is safer. The same text
is a Note row in the statistics table in Excel and WPS.

## Results

`analyze` returns JSON (also as text for clients that ignore structured
results) plus a PNG preview of each figure. The main fields:

- `analysis_id` for `redraw` (kept while the server runs, last 32)
- `fingerprint`, `fingerprint_rule`, `source`
- `warnings`, `notes`
- `analyses[]`: `name`, `test`, `chosen_by`, `decision_path`, `omnibus`,
  `comparisons[]` (`group_a`, `group_b`, `test`, `statistic`, `p_value`,
  `significance`), `groups[]` (`n`, `mean`, `sd`, `sem`), `summary`,
  `processed_data`, `methods_text`, `figure_legend`
- `figures[]` with the saved `path`s, `data_check[]`, `settings_used`,
  `standard_curve` (ELISA), `dose_response` (CCK-8 with `preset_fit_ic50` or a
  dose curve: `ic50`, `ic50_text` such as `>30` when 50 % is not reached,
  `ic50_95ci`, `unit`, `method`, `r_squared` and the curve's parameters)

A labeled WB or qPCR table gives one analysis and one figure per target;
saved files get `_<target>` added to the name.

From 1.8, with the letters format an analysis also carries `letters` (group
to letter). A table with a label column and `grouped_chart: true` is one
grouped chart for two factors (the labels may be numbers such as days or
doses; they are read as labels only with `grouped_chart`): `comparisons` is then empty, `groups[]` holds
one entry per cell (`cluster`, `name`), and `grouped` holds the result:
`analysis` (`two_way` or `per_cluster`), `cluster_factor`, `series_factor`,
`anova[]` (`source`, `ss`, `df`, `ms`, `f`, `p_value`,
`partial_eta_squared`), `within_clusters[]` (`cluster`, `comparisons[]`,
`letters`) and `between_clusters` (`comparisons[]`, `letters`).
