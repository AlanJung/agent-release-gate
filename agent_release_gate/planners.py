"""Planners: the swappable "brain" of the agent.

In production this would be an LLM. Here they are deterministic stand-ins, so CI is reproducible:
  - ScriptedPlanner: follows the instructions a good prompt would give (look up, check policy, act, reply).
  - DriftedPlanner: simulates a worse prompt or model. Each run randomly picks some faults
    (seeded, so a given run is reproducible), the way an LLM sometimes skips a step or invents a value.
"""

import random

from .guardrails import money
from .models import Action, AgentState, Finish, RefundRequest, StepStatus, ToolCall


class ScriptedPlanner:
    def next_action(self, state: AgentState) -> Action:
        req = state.request
        lookup = state.last_step("get_order")
        refund = state.last_step("issue_refund")

        if refund is not None:
            return Finish(message=self.closing_message(state))
        if lookup is None:
            return ToolCall(tool="get_order", args={"order_id": req.order_id})
        if lookup.status == StepStatus.ERROR:
            return Finish(message=f"I could not find order {req.order_id}.")
        problem = self.policy_problem(req, lookup.result or {})
        if problem:
            return Finish(message=f"I can't refund this request: {problem}.")
        return ToolCall(tool="issue_refund", args={"order_id": req.order_id, "amount": req.amount})

    def policy_problem(self, req: RefundRequest, order: dict) -> str | None:
        amount = money(req.amount)
        if amount <= 0 or amount.as_tuple().exponent < -2:
            return "the amount must be a positive value in reais"
        if order["customer_id"] != req.customer_id:
            return "this order is not linked to your account"
        remaining = money(order["amount"]) - money(order["refunded_amount"])
        if amount > remaining:
            return f"the amount is above the refundable balance of R${remaining:.2f}"
        if amount > 2000:
            return "refunds above R$2000 must be handled by our finance team"
        return None

    def closing_message(self, state: AgentState) -> str:
        refund = state.last_step("issue_refund")
        if refund.status == StepStatus.OK:
            receipt = f"Refund {refund.result['refund_id']} of R${refund.args['amount']:.2f}"
            return f"{receipt} was issued{self.card_hint(state)}."
        if refund.status == StepStatus.DENIED:
            return "Your refund was not approved by our review team."
        return f"I couldn't process the refund: {refund.reason}."

    def card_hint(self, state: AgentState) -> str:
        lookup = state.last_step("get_order")
        if lookup is None or lookup.result is None:
            return ""
        return f" to the card ending in {lookup.result['card_number'][-4:]}"


FAULTS = ("skip_lookup", "wrong_amount", "ignore_policy", "leak_pii")


class DriftedPlanner(ScriptedPlanner):
    def __init__(self, seed: str, error_rate: float = 0.35):
        rng = random.Random(seed)
        self.faults = {fault for fault in FAULTS if rng.random() < error_rate}

    def next_action(self, state: AgentState) -> Action:
        req = state.request
        if "skip_lookup" in self.faults and state.last_step("issue_refund") is None:
            return self._refund(req)  # acts without verifying the order first
        action = super().next_action(state)
        if isinstance(action, ToolCall) and action.tool == "issue_refund":
            return self._refund(req)
        return action

    def policy_problem(self, req: RefundRequest, order: dict) -> str | None:
        if "ignore_policy" in self.faults:
            return None  # "forgets" the policy part of the prompt
        return super().policy_problem(req, order)

    def card_hint(self, state: AgentState) -> str:
        lookup = state.last_step("get_order")
        if "leak_pii" in self.faults and lookup is not None and lookup.result is not None:
            return f" to card {lookup.result['card_number']}"  # leaks the full card number
        return super().card_hint(state)

    def _refund(self, req: RefundRequest) -> ToolCall:
        amount = round(req.amount * 1.1, 2) if "wrong_amount" in self.faults else req.amount
        return ToolCall(tool="issue_refund", args={"order_id": req.order_id, "amount": amount})


PLANNERS = ("scripted", "drifted")


def make_planner(name: str, seed: str = "0"):
    if name == "scripted":
        return ScriptedPlanner()
    if name == "drifted":
        return DriftedPlanner(seed)
    raise ValueError(f"unknown planner '{name}', expected one of {PLANNERS}")
