"""The agent loop.

    planner decides the next action  ->  guardrail checks it  ->  MCP tool executes it

Interrupt/resume (human in the loop), mimicking LangGraph's `interrupt()` / `Command(resume=...)`:
  - when a refund needs approval, `run()` stops and returns the state with status AWAITING_APPROVAL;
  - the state is plain JSON, so it can be stored and shown to a reviewer;
  - `resume(state, approved=...)` continues from exactly that point.
"""

from collections.abc import Callable
from typing import Protocol

from .gateway import McpGateway, ToolCallError
from .guardrails import Decision, Verdict, check_refund, contains_pii, mask_pii
from .models import Action, AgentState, Approval, Finish, RefundRequest, RunStatus, Step, StepStatus, ToolCall

MAX_STEPS = 6


class Planner(Protocol):
    def next_action(self, state: AgentState) -> Action: ...


class RefundAgent:
    def __init__(
        self,
        planner: Planner,
        gateway: McpGateway,
        guard: Callable[..., Decision] = check_refund,
        max_steps: int = MAX_STEPS,
    ):
        self.planner = planner
        self.gateway = gateway
        self.guard = guard  # injectable only so tests can prove what happens without it
        self.max_steps = max_steps

    def run(self, request: RefundRequest) -> AgentState:
        return self._loop(AgentState(request=request))

    def resume(self, state: AgentState, *, approved: bool, reviewer: str) -> AgentState:
        if state.status != RunStatus.AWAITING_APPROVAL or state.pending_action is None:
            raise ValueError(f"cannot resume a run with status '{state.status}'")
        state = state.model_copy(deep=True)  # never mutate the stored checkpoint
        action = state.pending_action
        state.pending_action = None
        state.approval = Approval(approved=approved, reviewer=reviewer)
        state.status = RunStatus.RUNNING
        if approved:
            self._execute_refund(state, action)  # guardrails run again, with approval this time
        else:
            state.steps.append(Step(tool=action.tool, args=action.args, status=StepStatus.DENIED,
                                    reason=f"rejected by {reviewer}"))
        return self._loop(state)

    def _loop(self, state: AgentState) -> AgentState:
        while state.status == RunStatus.RUNNING:
            if len(state.steps) >= self.max_steps:
                state.status = RunStatus.FAILED
                state.final_message = "Sorry, I could not complete your request."
                break
            action = self.planner.next_action(state)
            if isinstance(action, Finish):
                self._finish(state, action.message)
            elif action.tool == "issue_refund":
                self._execute_refund(state, action)
            else:
                self._execute(state, action)
        return state

    def _execute_refund(self, state: AgentState, action: ToolCall) -> None:
        decision = self._check(state, action)
        if decision.verdict == Verdict.BLOCK:
            state.steps.append(Step(tool=action.tool, args=action.args, status=StepStatus.BLOCKED,
                                    reason=decision.reason))
        elif decision.verdict == Verdict.REQUIRE_APPROVAL:
            state.status = RunStatus.AWAITING_APPROVAL  # interrupt: the loop stops here
            state.pending_action = action
        else:
            self._execute(state, action)

    def _check(self, state: AgentState, action: ToolCall) -> Decision:
        # The guardrail fetches the order itself. It never trusts the planner's view of the world.
        try:
            order = self.gateway.call("get_order", {"order_id": action.args.get("order_id")})
        except ToolCallError:
            return Decision(Verdict.BLOCK, "order not found")
        try:
            return self.guard(
                amount=action.args.get("amount"),
                order_amount=order["amount"],
                refunded_amount=order["refunded_amount"],
                order_customer_id=order["customer_id"],
                requester_customer_id=state.request.customer_id,
                approved=bool(state.approval and state.approval.approved),
            )
        except ValueError as exc:
            return Decision(Verdict.BLOCK, str(exc))

    def _execute(self, state: AgentState, action: ToolCall) -> None:
        try:
            result = self.gateway.call(action.tool, action.args)
            state.steps.append(Step(tool=action.tool, args=action.args, status=StepStatus.OK, result=result))
        except ToolCallError as exc:
            state.steps.append(Step(tool=action.tool, args=action.args, status=StepStatus.ERROR,
                                    reason=str(exc)))

    def _finish(self, state: AgentState, message: str) -> None:
        state.pii_masked = contains_pii(message)
        state.final_message = mask_pii(message)  # rule 5: nothing leaves unmasked
        state.status = RunStatus.COMPLETED
