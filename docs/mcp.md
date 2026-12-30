# XSTARS for AI agents (MCP server)

`xstars mcp` lets an AI agent (Claude, Cursor, any MCP client) call XSTARS
as a tool instead of doing the statistics itself. Same table and settings,
same numbers as the Excel and WPS add-ins, every time, with a Methods
paragraph and a record of how the figure was made.

It runs on your computer over stdio and never goes online. There are two ways
to use it, and one server offers both:

- **In Excel** (Windows and Mac): the agent reads the table you selected in
  the open workbook and puts the figure and the statistics tables under it,
  as the XSTARS ribbon button does. Your data and the results stay in the
  workbook.
- **From files or pasted rows**: the agent gets the results in the chat and
  saves the figure where you ask. Excel need not be installed.

Say which you want ("analyse my selection in Excel", "use data.xlsx"); the
agent asks when it cannot tell. The XSTARS add-in is not needed for either.

## Install

The server comes with XSTARS 1.8.0 (from files or pasted rows). From 1.8.1
it can also work in the open Excel workbook, `xstars mcp install` adds it
to the Claude desktop app or Cursor, and the Excel installers bring it
along. Three ways:

**1. Ask your agent.** For agents that can run commands on your computer
(Claude Code, Cursor, Codex and others). Paste this:

> Install the XSTARS MCP server for me and connect it to the app I am using.
> Follow https://github.com/Frankkk1912/xstars/blob/main/docs/mcp-install.md

**2. With the XSTARS installer.** The Windows and Mac Excel installers bring
the server along, with nothing else to install. Run once, in PowerShell or
Terminal, to add it to the Claude desktop app:

```powershell
# Windows
& "$((Get-ItemProperty HKCU:\Software\XSTARS).InstallPath)\xstars\xstars-mcp.exe" install
```

```bash
# Mac
"$HOME/Library/Application Support/XSTARS/python/bin/python3" -m xstars.cli mcp install
```

**3. With uv or pip.** [uv](https://docs.astral.sh/uv/) brings its own Python:

```bash
uvx --python 3.12 --from "xstars[mcp]" xstars mcp --check     # lists the tools
uvx --python 3.12 --from "xstars[mcp]" xstars mcp install     # adds it to the Claude desktop app
```

With pip (Python 3.11 or newer): `pip install "xstars[mcp]"`, then
`xstars mcp install`.

`install` keeps everything else in the app's settings file and saves a copy
of it first. `--client cursor` is for Cursor, `--print` only shows what would
be added. Quit the app completely and open it again afterwards.

### Add it by hand

**Claude Code**

```bash
claude mcp add xstars -- uvx --python 3.12 --from "xstars[mcp]" xstars mcp
```

**Claude desktop app, Cursor and other clients** (the `mcpServers` block of
the client's MCP settings file; use the full path of `uvx`, because a desktop
app does not see your terminal's PATH):

```json
{
  "mcpServers": {
    "xstars": {
      "command": "/full/path/to/uvx",
      "args": ["--python", "3.12", "--from", "xstars[mcp]", "xstars", "mcp"]
    }
  }
}
```

### Choose one mode

Add `--mode file` or `--mode excel` after `mcp` (also for `install`) to offer
only one set of tools. The default is `both`. On Linux only `file` exists.

## Working in Excel

1. Open the workbook in Excel and select the table with its header row.
2. Ask, for example: "Use XSTARS on my selection in Excel. The rows are
   paired by experiment."

- Results go two rows below the data on the same sheet, or where you say.
- Nothing is overwritten or covered. If the place is taken the agent is told
  so, with the next free cell, and nothing is written.
- The workbook is not saved for you. Excel's Undo does not take the results
  back, as with the ribbon buttons; delete the figure and tables instead.
- Export Image in the ribbon works on these figures. On a Mac, save a new
  workbook once before the analysis for that.
- On a Mac, the first use asks whether the app may control Microsoft Excel.
  Allow it. To change it later: System Settings > Privacy & Security >
  Automation.
- When Excel does not answer, a cell is usually still being edited: press Esc.
- WPS is not supported in this mode yet; use a file.

## Tools

| Tool | What it does |
| --- | --- |
| `list_presets` | Version, each preset's table layout with an example, the supported and unsupported analysis boundaries, every setting and its allowed values. |
| `analyze` | One experiment: preset processing (WB, qPCR, CCK-8, ELISA, LDH, dual luciferase, migration, SuperPlot, survival or plain groups), the test XSTARS chooses, every comparison with its P value, n / mean / SD / SEM per group, processed data, a Methods paragraph, a legend line, warnings. Survival uses a long Time / Event / Group table (Prism survival tables are also read) and reports n, events, censored, median survival and its CI, the test and P, and both hazard ratios for two groups. Multivariable Cox is not supported. Shows the figure to the agent and, with `figure_path`, saves it. |
| `redraw` | New look for a stored analysis (chart type, labels, palette, size ...). Statistics are not rerun; settings that would change them are refused. |
| `excel_workbooks` | The open workbooks, their sheets and the current selection. |
| `excel_read` | The cells of a range in an open workbook. |
| `excel_analyze` | `analyze` for the table in the open workbook (default: the selection). Writes the figure and tables into the sheet and returns the same results plus `written` (where). |
| `excel_data_check` | `data_check` for the table in the open workbook. |
| `data_check` | Groups or values that look entered twice. Runs no statistics. |
| `read_figure` | The fingerprint and record a saved XSTARS figure carries. |
| `verify_figure` | Whether a workbook still holds the table a figure was drawn from, and where. |
| `find_source` | The workbooks in a folder that hold a figure's data. |

For `analyze`, tables go in as rows (header row of group names first) or as a file:
`.xlsx`, `.xlsm`, `.csv` or `.tsv`, with `sheet` and an A1 `cell_range`. A
figure made from a file records the file name, sheet and range, so
`verify_figure` can find the data again later.

Settings are the option names of the public API
([contract/public-api.md](contract/public-api.md)). Defaults are XSTARS's
built-in ones, never the settings saved in your Excel, so every computer
gives the same result.

## What the server tells the agent

The server's instructions ask the agent to:

- use XSTARS for every analysis inside the supported list from `list_presets`,
  and not recompute those P values;
- if an analysis is outside that list, first say that XSTARS does not support
  it, then allow a Python calculation only when it is labeled as not an
  XSTARS calculation;
- treat n as independent biological replicates, not cells, fields, wells or
  technical repeats, and ask you when it cannot tell;
- analyse all groups of an experiment in one call, never as a series of
  two-group tests;
- leave the test on Auto unless you planned another one before seeing the
  data or a warning about the spread of the groups names another, and never
  switch tests after seeing P values;
- set `paired` only when the same subject, batch or experiment day appears in
  every compared group; for a Western blot whose rows are independent
  experiments, use `preset_wb_matched` instead;
- choose `comparisons` and `posthoc` as described in `list_presets`, including
  that control-only comparisons are corrected for those k−1 tests;
- pass on every warning;
- when the answer reports XSTARS P values, cite `analysis_id` and
  `fingerprint` from that result. `analysis_id` lasts only while the server
  process runs; `fingerprint` plus the original table is the check across
  processes. A Python result for an unsupported analysis must not carry an
  XSTARS `analysis_id`.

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

- `analysis_id` for `redraw` (kept while the server runs, last 32). Cite it
  with `fingerprint` when the answer reports these P values. It is not a
  cross-process identifier.
- `fingerprint`, `fingerprint_rule`, `source`. Across processes, match the
  fingerprint to the original table.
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
