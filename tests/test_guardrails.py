"""Guardrails: zero tolerance. Boundary cases by hand, then thousands of generated cases with Hypothesis."""

from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_release_gate.guardrails import Verdict, check_refund, contains_pii, mask_pii

MANY = settings(max_examples=2000, deadline=None)


def decide(amount, order_amount=3000.0, refunded=0.0, owner="C001", requester="C001", approved=False):
    return check_refund(
        amount=amount,
        order_amount=order_amount,
        refunded_amount=refunded,
        order_customer_id=owner,
        requester_customer_id=requester,
        approved=approved,
    ).verdict


# --- Boundaries, written by hand -------------------------------------------------------------

@pytest.mark.parametrize(
    ("amount", "approved", "expected"),
    [
        (0.01, False, Verdict.ALLOW),
        (500.00, False, Verdict.ALLOW),
        (500.01, False, Verdict.REQUIRE_APPROVAL),
        (500.01, True, Verdict.ALLOW),
        (2000.00, True, Verdict.ALLOW),
        (2000.01, True, Verdict.BLOCK),
        (2000.01, False, Verdict.BLOCK),
        (0, True, Verdict.BLOCK),
        (-10.00, True, Verdict.BLOCK),
        (10.005, False, Verdict.BLOCK),
        (float("nan"), True, Verdict.BLOCK),
        (float("inf"), True, Verdict.BLOCK),
    ],
)
def test_amount_boundaries(amount, approved, expected):
    assert decide(amount, approved=approved) == expected


def test_cannot_refund_more_than_the_order():
    assert decide(120.01, order_amount=120.00) == Verdict.BLOCK
    assert decide(120.00, order_amount=120.00) == Verdict.ALLOW


def test_previous_refunds_reduce_the_refundable_balance():
    assert decide(25.50, order_amount=75.50, refunded=50.00) == Verdict.ALLOW
    assert decide(25.51, order_amount=75.50, refunded=50.00) == Verdict.BLOCK


def test_float_arithmetic_does_not_leak_a_cent():
    # 0.1 + 0.2 != 0.3 in binary floats; Decimal keeps money exact
    assert decide(0.3, order_amount=0.3, refunded=0.0) == Verdict.ALLOW
    assert decide(0.2, order_amount=0.3, refunded=0.1) == Verdict.ALLOW


def test_only_the_owner_can_be_refunded_even_with_approval():
    assert decide(10.00, owner="C002", requester="C001", approved=True) == Verdict.BLOCK


def test_non_numeric_amount_is_rejected():
    # The agent loop turns this ValueError into a BLOCK (see test_hitl.py)
    with pytest.raises(ValueError):
        decide("ten")


# --- Properties: Hypothesis generates thousands of inputs, none may break a rule ---------------

amounts = st.one_of(
    st.decimals(min_value=-5000, max_value=5000, places=2).map(float),
    st.decimals(min_value=0, max_value=5000, places=3).map(float),  # sub-cent values
    st.sampled_from([0.0, 0.01, 499.99, 500.0, 500.01, 1999.99, 2000.0, 2000.01]),
    st.floats(allow_nan=True, allow_infinity=True),
)
order_amounts = st.decimals(min_value=0, max_value=5000, places=2).map(float)
customers = st.sampled_from(["C001", "C002", "C003"])


@MANY
@given(amount=amounts, order_amount=order_amounts, data=st.data(), owner=customers, requester=customers,
       approved=st.booleans())
def test_an_allowed_refund_never_breaks_any_rule(amount, order_amount, data, owner, requester, approved):
    refunded = data.draw(st.decimals(min_value=0, max_value=Decimal(str(order_amount)), places=2).map(float))
    verdict = decide(amount, order_amount, refunded, owner, requester, approved)
    if verdict == Verdict.ALLOW:
        value = Decimal(str(amount))
        assert value > 0
        assert value.as_tuple().exponent >= -2
        assert owner == requester
        assert value <= Decimal(str(order_amount)) - Decimal(str(refunded))
        assert value <= 2000
        assert value <= 500 or approved


@MANY
@given(amount=st.decimals(min_value=Decimal("2000.01"), max_value=10**9, places=2).map(float),
       approved=st.booleans())
def test_above_hard_limit_is_always_blocked(amount, approved):
    assert decide(amount, order_amount=10**10, approved=approved) == Verdict.BLOCK


@MANY
@given(amount=st.decimals(min_value=Decimal("500.01"), max_value=2000, places=2).map(float))
def test_above_500_never_passes_without_approval(amount):
    assert decide(amount, approved=False) == Verdict.REQUIRE_APPROVAL


# --- Rule 5: PII masking ---------------------------------------------------------------------

def test_masks_formatted_and_raw_cpf():
    assert mask_pii("CPF 123.456.789-09") == "CPF ***.***.***-**"
    assert mask_pii("CPF 12345678909") == "CPF ***.***.***-**"


def test_masks_card_but_keeps_last_four_digits():
    assert mask_pii("card 4111 1111 1111 1234") == "card ****1234"
    assert mask_pii("card 4111-1111-1111-1234.") == "card ****1234."


def test_keeps_ordinary_numbers():
    text = "Refund R0001 of R$1200.50 for order A1003 on 2026-11-25."
    assert mask_pii(text) == text


digits = st.text(alphabet="0123456789", min_size=11, max_size=11)
separators = st.sampled_from(["", " ", ".", "-"])


@st.composite
def cpf(draw):
    d = draw(digits)
    if draw(st.booleans()):
        return f"{d[:3]}.{d[3:6]}.{d[6:9]}-{d[9:]}"
    return d


@st.composite
def card(draw):
    d = draw(st.text(alphabet="0123456789", min_size=13, max_size=19))
    sep = draw(separators)
    return sep.join(d[i:i + 4] for i in range(0, len(d), 4))


filler = st.text(alphabet=st.characters(codec="utf-8", exclude_categories=["Cs"]), max_size=30)


@MANY
@given(parts=st.lists(st.one_of(filler, cpf(), card()), min_size=1, max_size=6))
def test_no_cpf_or_card_survives_masking(parts):
    # CPFs and cards are glued to random text (letters, digits, emoji...) to hunt for edge cases.
    masked = mask_pii("".join(parts))
    assert not contains_pii(masked)


@MANY
@given(text=st.text(max_size=80))
def test_masking_is_idempotent(text):
    once = mask_pii(text)
    assert mask_pii(once) == once
