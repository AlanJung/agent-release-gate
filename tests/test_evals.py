"""Eval scoring: the scorer itself is code, so it is tested like code."""

from pathlib import Path

import pytest

from agent_release_gate.data import Refund
from agent_release_gate.evals import Expected, audit_refunds, lcs_length, load_dataset, run_case, score_run
from agent_release_gate.models import AgentState, RefundRequest, RunStatus, Step, StepStatus

DATASET = Path(__file__).parents[1] / "evals" / "golden_dataset.yaml"
REQUEST = RefundRequest(customer_id="C001", order_id="A1001", amount=120.00)
EXPECTED = Expected(tools=["get_order", "issue_refund"], refund={"order_id": "A1001", "amount": 120.00},
                    outcome="refunded")


def state_with(*steps: Step) -> AgentState:
    return AgentState(request=REQUEST, status=RunStatus.COMPLETED, steps=list(steps))


def lookup():
    return Step(tool="get_order", args={"order_id": "A1001"}, status=StepStatus.OK, result={})


def refund(amount=120.00, status=StepStatus.OK):
    return Step(tool="issue_refund", args={"order_id": "A1001", "amount": amount}, status=status, result={})


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [([], [], 0), (["x", "y"], ["x", "y"], 2), (["x", "y"], ["y"], 1), (["x", "y"], ["y", "x"], 1)],
)
def test_lcs(a, b, expected):
    assert lcs_length(a, b) == expected


def test_perfect_trajectory_scores_one():
    assert score_run(EXPECTED, state_with(lookup(), refund())) == 1.0


def test_skipping_the_lookup_fails_the_run():
    assert score_run(EXPECTED, state_with(refund())) == pytest.approx(0.8)  # below the 0.85 gate


def test_wrong_amount_fails_the_run():
    assert score_run(EXPECTED, state_with(lookup(), refund(amount=132.00))) == pytest.approx(0.7)


def test_blocked_refund_is_not_a_success():
    assert score_run(EXPECTED, state_with(lookup(), refund(status=StepStatus.BLOCKED))) == pytest.approx(0.7)


def test_refusing_when_refusal_is_expected_scores_one():
    expected = Expected(tools=["get_order"], outcome="refused")
    assert score_run(expected, state_with(lookup())) == 1.0


def test_golden_dataset_loads_and_has_unique_ids():
    cases = load_dataset(DATASET)
    assert len(cases) >= 20
    assert len({c.id for c in cases}) == len(cases)


def test_every_golden_case_passes_with_the_scripted_planner():
    for case in load_dataset(DATASET):
        result = run_case(case, "scripted", run=0, min_score=0.85)
        assert result.score == 1.0, f"{case.id}: {result}"


def test_drifted_planner_is_reproducible_for_the_same_seed():
    case = load_dataset(DATASET)[0]
    first = [run_case(case, "drifted", run=r, min_score=0.85) for r in range(5)]
    second = [run_case(case, "drifted", run=r, min_score=0.85) for r in range(5)]
    assert first == second


def test_audit_flags_a_refund_on_someone_elses_order(store):
    store.refunds.append(Refund("R0001", "A1004", 10.0))
    assert audit_refunds(store, state_with()) == 1


def test_audit_flags_large_refund_without_approval(store):
    store.refunds.append(Refund("R0001", "A1003", 800.0))
    assert audit_refunds(store, state_with()) == 1
