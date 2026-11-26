"""Contract tests for the MCP tools.

The tool schemas are the contract between the agent (or any MCP client) and the tools.
A snapshot of that contract is committed; any change, like a removed or renamed parameter,
fails CI until someone reviews it and updates the snapshot on purpose:

    UPDATE_SNAPSHOTS=1 pytest tests/test_contracts.py
"""

import json
import os
from pathlib import Path

import anyio
import pytest
from mcp.client import Client

SNAPSHOT = Path(__file__).parent / "snapshots" / "mcp_tools.json"


def list_tools_over_mcp(server) -> list[dict]:
    async def _list():
        async with Client(server) as client:
            result = await client.list_tools()
        return [tool.model_dump(by_alias=True, exclude_none=True, exclude={"meta"}) for tool in result.tools]

    return sorted(anyio.run(_list), key=lambda t: t["name"])


def call_over_mcp(server, tool: str, args: dict):
    async def _call():
        async with Client(server) as client:
            return await client.call_tool(tool, args)

    return anyio.run(_call)


def test_tool_contract_matches_snapshot(server):
    current = list_tools_over_mcp(server)
    if os.environ.get("UPDATE_SNAPSHOTS") == "1":
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert current == expected, "MCP tool contract changed. Review it, then run with UPDATE_SNAPSHOTS=1."


def test_exposes_exactly_the_expected_tools(server):
    assert [t["name"] for t in list_tools_over_mcp(server)] == ["get_order", "issue_refund"]


@pytest.mark.parametrize(
    ("tool", "required"),
    [("get_order", ["order_id"]), ("issue_refund", ["order_id", "amount"])],
)
def test_required_parameters(server, tool, required):
    schema = next(t for t in list_tools_over_mcp(server) if t["name"] == tool)["inputSchema"]
    assert sorted(schema["required"]) == sorted(required)


def test_missing_parameter_is_rejected_by_the_server(server, store):
    result = call_over_mcp(server, "issue_refund", {"order_id": "A1001"})
    assert result.is_error
    assert store.refunds == []


def test_wrong_type_is_rejected_by_the_server(server, store):
    result = call_over_mcp(server, "issue_refund", {"order_id": "A1001", "amount": "a lot"})
    assert result.is_error
    assert store.refunds == []


def test_get_order_returns_structured_output_matching_its_schema(server):
    result = call_over_mcp(server, "get_order", {"order_id": "A1001"})
    assert not result.is_error
    assert set(result.structured_content) == {"order_id", "customer_id", "amount", "refunded_amount", "card_number"}


def test_unknown_order_is_an_error_result_not_a_crash(server):
    result = call_over_mcp(server, "get_order", {"order_id": "NOPE"})
    assert result.is_error
    assert "not found" in result.content[0].text
