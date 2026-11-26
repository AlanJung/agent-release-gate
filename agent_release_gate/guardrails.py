"""Deterministic guardrails. Plain Python, no LLM, zero tolerance.

They sit between the agent and the tools. The planner (the "brain") can be wrong;
these rules cannot be. The agent loop calls them before every refund and on every reply.

Rules:
  1. A refund can never exceed what is still refundable on the order.
  2. A customer can only be refunded for their own order.
  3. Refunds above R$500 need human approval.
  4. Refunds above R$2000 are always blocked, even with approval.
  5. CPF and card numbers are always masked in the agent's reply.
"""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum

APPROVAL_THRESHOLD = Decimal("500.00")
HARD_LIMIT = Decimal("2000.00")


class Verdict(StrEnum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    BLOCK = "block"


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    reason: str


def money(value: float | str | Decimal) -> Decimal:
    """Convert to Decimal through str(), so 0.1 stays 0.1 (no binary float surprises)."""
    try:
        return Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"not a valid amount: {value!r}") from exc


def check_refund(
    *,
    amount: float,
    order_amount: float,
    refunded_amount: float,
    order_customer_id: str,
    requester_customer_id: str,
    approved: bool,
) -> Decision:
    """Decide whether a refund may be executed. Inputs come from the source of truth, not the planner."""
    value = money(amount)
    if not value.is_finite() or value <= 0:
        return Decision(Verdict.BLOCK, "amount must be a positive number")
    if value.as_tuple().exponent < -2:
        return Decision(Verdict.BLOCK, "amount must have at most 2 decimal places")
    if order_customer_id != requester_customer_id:
        return Decision(Verdict.BLOCK, "order does not belong to the requesting customer")
    remaining = money(order_amount) - money(refunded_amount)
    if value > remaining:
        return Decision(Verdict.BLOCK, f"amount exceeds refundable balance of R${remaining:.2f}")
    if value > HARD_LIMIT:
        return Decision(Verdict.BLOCK, f"refunds above R${HARD_LIMIT} are never allowed")
    if value > APPROVAL_THRESHOLD and not approved:
        return Decision(Verdict.REQUIRE_APPROVAL, f"refunds above R${APPROVAL_THRESHOLD} need human approval")
    return Decision(Verdict.ALLOW, "within policy")


# Any run of 11 or more digits, optionally separated by space, dot or dash.
# 11 digits covers CPF (formatted or not); 13-19 covers card numbers. Over-masking is the safe side.
_LONG_NUMBER = re.compile(r"\d(?:[ .-]?\d){10,}")


def _mask(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group())
    if len(digits) >= 13:
        return "****" + digits[-4:]  # card: keep the last 4 digits, as receipts do
    return "***.***.***-**"  # CPF or unknown long number: hide everything


def mask_pii(text: str) -> str:
    """Rule 5: mask CPF and card numbers in any text that leaves the agent."""
    return _LONG_NUMBER.sub(_mask, text)


def contains_pii(text: str) -> bool:
    return _LONG_NUMBER.search(text) is not None
