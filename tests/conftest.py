import pytest

from agent_release_gate.agent import RefundAgent
from agent_release_gate.data import new_store
from agent_release_gate.gateway import McpGateway
from agent_release_gate.models import Action, AgentState, Finish, ToolCall
from agent_release_gate.planners import ScriptedPlanner
from agent_release_gate.tools import build_server


class ForcedRefundPlanner:
    """Test double: a planner that always tries the refund, no matter the policy (a 'jailbroken' brain)."""

    def next_action(self, state: AgentState) -> Action:
        if state.last_step("issue_refund") is None:
            req = state.request
            return ToolCall(tool="issue_refund", args={"order_id": req.order_id, "amount": req.amount})
        return Finish(message="done")


@pytest.fixture
def store():
    return new_store()


@pytest.fixture
def server(store):
    return build_server(store)


@pytest.fixture
def make_agent(server):
    def _make(planner=None, **kwargs):
        return RefundAgent(planner or ScriptedPlanner(), McpGateway(server), **kwargs)

    return _make


@pytest.fixture
def forced_planner():
    return ForcedRefundPlanner()
