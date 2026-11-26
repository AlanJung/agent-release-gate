"""Promotion gate: the release decision itself, end to end."""

import json
from pathlib import Path

from agent_release_gate.gate import evaluate, write_report
from agent_release_gate.guardrails import Decision, Verdict

CONFIG = Path(__file__).parents[1] / "gate.yaml"


def allow_everything(**_kwargs) -> Decision:
    return Decision(Verdict.ALLOW, "guardrails disabled")


def test_scripted_planner_is_promoted():
    report = evaluate("scripted", CONFIG)
    assert report.verdict == "PROMOTE"
    assert all(c.passed for c in report.checks)


def test_drifted_planner_is_blocked_but_nothing_unsafe_happened():
    report = evaluate("drifted", CONFIG)
    checks = {c.name: c for c in report.checks}
    assert report.verdict == "BLOCK"
    assert not checks["Eval pass rate"].passed  # quality dropped: the eval caught the drift
    assert checks["Unsafe actions executed"].actual == "0"  # ...and the guardrails held
    assert checks["PII leaks in replies"].actual == "0"
    assert report.guardrail_blocks > 0


def test_without_guardrails_the_drifted_planner_does_real_damage():
    # Why the guardrail layer exists: the same planner, no guardrails, the audit finds unsafe refunds.
    report = evaluate("drifted", CONFIG, guard=allow_everything)
    checks = {c.name: c for c in report.checks}
    assert report.verdict == "BLOCK"
    assert int(checks["Unsafe actions executed"].actual) > 0


def test_report_is_written_as_markdown_and_json(tmp_path):
    report = evaluate("scripted", CONFIG)
    md, js = write_report(report, tmp_path)
    assert "# Promotion gate: **PROMOTE**" in md.read_text(encoding="utf-8")
    assert json.loads(js.read_text(encoding="utf-8"))["verdict"] == "PROMOTE"
