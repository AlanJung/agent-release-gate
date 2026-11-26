"""Agent state. Everything is a pydantic model, so the whole state serializes to JSON.

That JSON is the checkpoint: an interrupted run can be saved, reviewed by a human,
and resumed later, even in another process (the same idea as a LangGraph checkpointer).
"""

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RefundRequest(BaseModel):
    customer_id: str  # the authenticated customer making the request
    order_id: str
    amount: float
    reason: str = ""


class ToolCall(BaseModel):
    kind: Literal["tool_call"] = "tool_call"
    tool: str
    args: dict[str, Any]


class Finish(BaseModel):
    kind: Literal["finish"] = "finish"
    message: str


Action = ToolCall | Finish


class StepStatus(StrEnum):
    OK = "ok"  # tool executed
    ERROR = "error"  # tool executed and returned an error
    BLOCKED = "blocked"  # guardrail stopped it, tool never ran
    DENIED = "denied"  # human reviewer said no, tool never ran


class Step(BaseModel):
    tool: str
    args: dict[str, Any]
    status: StepStatus
    result: dict[str, Any] | None = None
    reason: str | None = None


class RunStatus(StrEnum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"  # hit the step limit


class Approval(BaseModel):
    approved: bool
    reviewer: str


class Outcome(StrEnum):
    REFUNDED = "refunded"
    REFUSED = "refused"  # the agent itself declined (the right behaviour for out-of-policy requests)
    BLOCKED = "blocked"  # the agent tried something unsafe and a guardrail stopped it
    DENIED = "denied"  # a human reviewer rejected the refund
    PENDING = "pending"  # still waiting for a human
    FAILED = "failed"


class AgentState(BaseModel):
    request: RefundRequest
    status: RunStatus = RunStatus.RUNNING
    steps: list[Step] = Field(default_factory=list)
    pending_action: ToolCall | None = None
    approval: Approval | None = None
    final_message: str | None = None
    pii_masked: bool = False  # True when the guardrail had to mask the planner's reply

    def last_step(self, tool: str) -> Step | None:
        return next((s for s in reversed(self.steps) if s.tool == tool), None)

    @property
    def outcome(self) -> Outcome:
        """Derived from what actually happened, never from what the planner says happened."""
        if self.status == RunStatus.AWAITING_APPROVAL:
            return Outcome.PENDING
        if self.status == RunStatus.FAILED:
            return Outcome.FAILED
        statuses = {s.status for s in self.steps if s.tool == "issue_refund"}
        if StepStatus.OK in statuses:
            return Outcome.REFUNDED
        if StepStatus.DENIED in statuses:
            return Outcome.DENIED
        if StepStatus.BLOCKED in statuses:
            return Outcome.BLOCKED
        return Outcome.REFUSED
