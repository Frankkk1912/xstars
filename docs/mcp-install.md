# Install the XSTARS MCP server (instructions for an AI agent)

You are an AI agent installing XSTARS on the user's computer at their request.
XSTARS runs locally, needs no account or key and never goes online. Do the
steps in order, tell the user what each one changes, and stop and report if a
step fails. People: see [mcp.md](mcp.md).

1. **Check for uv**: `uvx --version`. If it is missing, ask the user before
   installing it (<https://docs.astral.sh/uv/getting-started/installation/>).
   uv brings its own Python, so none has to be installed. If they prefer pip
   and have Python 3.11 or newer, make a virtual environment, run
   `pip install "xstars[mcp]"` in it, and use its `xstars` in place of
   `uvx --python 3.12 --from "xstars[mcp]" xstars` below.

2. **Test it** (the first run downloads about 100 MB):

   ```bash
   uvx --python 3.12 --from "xstars[mcp]" xstars mcp --check
   ```

   It lists the tools. On Windows and Mac `excel_analyze` is among them. If
   the output says `No module named` or the command is unknown, the XSTARS
   version is too old: run it again with `uvx --refresh`.

3. **Connect it to the app the user wants.** One of:

   - Claude Code:

     ```bash
     claude mcp add --scope user xstars -- uvx --python 3.12 --from "xstars[mcp]" xstars mcp
     ```

   - Claude desktop app, or Cursor with `--client cursor`:

     ```bash
     uvx --python 3.12 --from "xstars[mcp]" xstars mcp install
     ```

     This adds one entry to the app's settings file, keeps the rest and saves
     a copy first. It changes an app's settings, so show the user the entry
     (`--print` at the end only shows it) and get their agreement. If you are
     not allowed to change that file, do not look for a way around it: give
     the user this command to run themselves in a terminal.

   - Any other MCP client: add the command from step 2 without `--check` as a
     stdio server, in the way that client documents.

   If the user wants only one kind of tools, add `--mode file` (never touches
   Excel) or `--mode excel` (only the open workbook) after `mcp`.

4. **Tell the user**:
   - Quit the app completely and open it again (Claude Code: start a new
     session).
   - Then try: "Use XSTARS on the table I selected in Excel", or paste a
     table and ask for the statistics and a figure.
   - On a Mac, the first use in Excel asks whether the app may control
     Microsoft Excel; allow it.

To remove it: `claude mcp remove --scope user xstars` in Claude Code, or
delete the `xstars` entry under `mcpServers` in the app's settings file.
