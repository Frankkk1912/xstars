"""The MCP server as a client starts it: a program that talks over stdio.

``XSTARS_MCP_COMMAND`` names a packaged server to test instead of the source.
"""

from __future__ import annotations

import asyncio
import os
import sys

import pytest

pytest.importorskip("mcp", reason="the MCP server needs the optional mcp package")

from mcp import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402


def test_a_client_can_start_it_and_analyse_a_table():
    packaged = os.environ.get("XSTARS_MCP_COMMAND")
    command, arguments = (
        (os.path.abspath(packaged), []) if packaged else (sys.executable, ["-m", "xstars.cli", "mcp"])
    )
    table = [["Control", "Drug A", "Drug B"], [1.0, 1.9, 2.6], [1.1, 2.1, 2.9], [0.9, 1.8, 3.1]]

    async def run():
        server = stdio_client(StdioServerParameters(command=command, args=arguments))
        async with Client(server) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            return names, await client.call_tool("analyze", {"table": table})

    names, result = asyncio.run(run())
    assert not result.is_error, result.content[0].text
    assert result.structured_content["analyses"][0]["test"] == "One-way ANOVA + Dunnett"
    assert [item.type for item in result.content] == ["text", "image"]
    if packaged and sys.platform == "win32":
        assert "excel_analyze" in names
