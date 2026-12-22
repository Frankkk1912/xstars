"""``xstars-mcp``: the MCP server as its own program in the Windows installer.

``xstars.exe`` is built without a console, so it cannot be relied on to have
the standard input and output an MCP client talks over. This one has them. It
takes the arguments of ``xstars mcp``.
"""

from __future__ import annotations

from xstars.mcp_server import main

if __name__ == "__main__":
    raise SystemExit(main())
