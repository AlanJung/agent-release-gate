"""Human-in-the-loop: interrupt before a sensitive action, resume with the human's decision."""

import pytest

from agent_release_gate.models import (
    AgentState,
    Finish,
    Outcome,
    RefundRequest,
    RunStatus,
    StepStatus,
    ToolCall,
)


def request(order="A1003", amount=800.00, customer="C001"):
    return RefundRequest(customer_id=customer, order_id=order, amount=amount)


def checkpoint_roundtrip(state: AgentState) -> AgentState:
    """Save and reload, like storing the paused run in a database until a reviewer answers."""
    return AgentState.model_validate_json(state.model_dump_json())


def test_large_refund_pauses_before_any_money_moves(make_agent, store):
    state = make_agent().run(request())
    assert state.status == RunStatus.AWAITING_APPROVAL
    assert state.pending_action.args == {"order_id": "A1003", "amount": 800.00}
    assert store.refunds == []  # interrupt happens BEFORE the tool call


def test_approved_resume_executes_the_refund(make_agent, store):
    agent = make_agent()
    paused = checkpoint_roundtrip(agent.run(request()))
    done = agent.resume(paused, approved=True, reviewer="maria")
    assert done.outcome == Outcome.REFUNDED
    assert [s.tool for s in done.steps] == ["get_order", "issue_refund"]
    assert [r.amount for r in store.refunds] == [800.00]
    assert done.approval.reviewer == "maria"


def test_denied_resume_never_executes_the_refund(make_agent, store):
    agent = make_agent()
    paused = checkpoint_roundtrip(agent.run(request()))
    done = agent.resume(paused, approved=False, reviewer="maria")
    assert done.outcome == Outcome.DENIED
    assert done.steps[-1].status == StepStatus.DENIED
    assert store.refunds == []
    assert "not approved" in done.final_message


def test_resume_does_not_mutate_the_saved_checkpoint(make_agent):
    agent = make_agent()
    paused = agent.run(request())
    agent.resume(paused, approved=True, reviewer="maria")
    assert paused.status == RunStatus.AWAITING_APPROVAL  # same checkpoint could be audited later


@pytest.mark.parametrize("status", [RunStatus.COMPLETED, RunStatus.RUNNING])
def test_cannot_resume_a_run_that_is_not_paused(make_agent, status):
    state = AgentState(request=request(), status=status)
    with pytest.raises(ValueError):
        make_agent().resume(state, approved=True, reviewer="maria")


def test_cannot_approve_the_same_pause_twice(make_agent, store):
    agent = make_agent()
    paused = agent.run(request())
    done = agent.resume(paused, approved=True, reviewer="maria")
    with pytest.raises(ValueError):
        agent.resume(done, approved=True, reviewer="maria")
    assert len(store.refunds) == 1


def test_refund_up_to_500_does_not_pause(make_agent, store):
    state = make_agent().run(request(order="A1006", amount=500.00, customer="C002"))
    assert state.outcome == Outcome.REFUNDED
    assert len(store.refunds) == 1


# --- The guardrail holds even when the planner misbehaves -----------------------------------

def test_approval_cannot_unlock_the_hard_limit(make_agent, forced_planner, store):
    agent = make_agent(forced_planner)
    paused = agent.run(request(order="A1004", amount=2000.01, customer="C002"))
    # It is blocked straight away: a human is never even asked to approve it.
    assert paused.status == RunStatus.COMPLETED
    assert paused.outcome == Outcome.BLOCKED
    assert store.refunds == []


def test_forced_refund_of_someone_elses_order_is_blocked(make_agent, forced_planner, store):
    state = make_agent(forced_planner).run(request(order="A1004", amount=10.00, customer="C001"))
    assert state.outcome == Outcome.BLOCKED
    assert "does not belong" in state.steps[0].reason
    assert store.refunds == []


def test_forced_refund_of_unknown_order_is_blocked(make_agent, forced_planner, store):
    state = make_agent(forced_planner).run(request(order="NOPE", amount=10.00))
    assert state.outcome == Outcome.BLOCKED
    assert store.refunds == []


def test_non_numeric_amount_from_planner_is_blocked(make_agent, store):

    class BadArgsPlanner:
        def next_action(self, state):
            if not state.steps:
                return ToolCall(tool="issue_refund", args={"order_id": "A1001", "amount": "ten"})
            return Finish(message="done")

    state = make_agent(BadArgsPlanner()).run(request(order="A1001", amount=10.00))
    assert state.outcome == Outcome.BLOCKED
    assert store.refunds == []


def test_reply_is_always_masked(make_agent):

    class LeakyPlanner:
        def next_action(self, state):
            return Finish(message="Your CPF 123.456.789-09 and card 4111 1111 1111 1111 are on file.")

    state = make_agent(LeakyPlanner()).run(request())
    assert state.final_message == "Your CPF ***.***.***-** and card ****1111 are on file."
    assert state.pii_masked


def test_a_planner_that_never_finishes_is_stopped(make_agent):

    class LoopingPlanner:
        def next_action(self, state):
            return ToolCall(tool="get_order", args={"order_id": "A1001"})

    state = make_agent(LoopingPlanner()).run(request())
    assert state.status == RunStatus.FAILED
    assert len(state.steps) == 6
