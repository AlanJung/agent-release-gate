"""Synchronous bridge from the agent loop to the MCP tools.

Every call goes through a real MCP client session (in-process transport), so the agent
talks to the tools over the MCP protocol, not by calling Python functions directly.
"""

from typing import Any

import anyio
from mcp.client import Client
from mcp.server.mcpserver import MCPServer


class ToolCallError(Exception):
    """The tool returned an MCP error result (`isError: true`)."""


class McpGateway:
    def __init__(self, server: MCPServer):
        self._server = server

    def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        return anyio.run(self._call, tool, args)

    async def _call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        async with Client(self._server) as client:
            result = await client.call_tool(tool, args)
        if result.is_error:
            text = " ".join(getattr(block, "text", "") for block in result.content)
            raise ToolCallError(text)
        return result.structured_content or {}
