"""Command line interface.

    python -m agent_release_gate gate --planner scripted     # PROMOTE or BLOCK, writes reports/
    python -m agent_release_gate run --customer C001 --order A1003 --amount 800
    python -m agent_release_gate resume --approve            # or --deny
"""

import argparse
import sys
from pathlib import Path

from .agent import RefundAgent
from .data import new_store
from .gate import evaluate, write_report
from .gateway import McpGateway
from .models import AgentState, RefundRequest, RunStatus
from .planners import PLANNERS, make_planner
from .tools import build_server

STATE_FILE = Path("agent_state.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_release_gate")
    sub = parser.add_subparsers(dest="command", required=True)

    gate = sub.add_parser("gate", help="run the eval suite and decide PROMOTE or BLOCK")
    gate.add_argument("--planner", choices=PLANNERS, default="scripted")
    gate.add_argument("--config", default="gate.yaml")

    run = sub.add_parser("run", help="run a single refund request")
    run.add_argument("--customer", required=True)
    run.add_argument("--order", required=True)
    run.add_argument("--amount", type=float, required=True)
    run.add_argument("--planner", choices=PLANNERS, default="scripted")

    resume = sub.add_parser("resume", help="answer a paused run (reads agent_state.json)")
    decision = resume.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", action="store_true")
    decision.add_argument("--deny", action="store_true")
    resume.add_argument("--reviewer", default="reviewer")
    resume.add_argument("--planner", choices=PLANNERS, default="scripted")

    args = parser.parse_args(argv)
    if args.command == "gate":
        return cmd_gate(args)
    agent = RefundAgent(make_planner(args.planner), McpGateway(build_server(new_store())))
    if args.command == "run":
        state = agent.run(RefundRequest(customer_id=args.customer, order_id=args.order, amount=args.amount))
    else:
        state = AgentState.model_validate_json(STATE_FILE.read_text(encoding="utf-8"))
        state = agent.resume(state, approved=args.approve, reviewer=args.reviewer)
    print_state(state)
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    report = evaluate(args.planner, args.config)
    md, js = write_report(report)
    for check in report.checks:
        print(f"  [{'PASS' if check.passed else 'FAIL'}] {check.name}: {check.actual} (threshold {check.threshold})")
    print(f"  Guardrail blocks: {report.guardrail_blocks}, masked replies: {report.pii_masked_replies}")
    print(f"\nVERDICT: {report.verdict}   (evidence: {md}, {js})")
    return 0 if report.verdict == "PROMOTE" else 1


def print_state(state: AgentState) -> None:
    for i, step in enumerate(state.steps, 1):
        detail = step.reason or ""
        print(f"  {i}. {step.tool}({step.args}) -> {step.status.value} {detail}".rstrip())
    if state.status == RunStatus.AWAITING_APPROVAL:
        STATE_FILE.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nPAUSED: {state.pending_action.tool}({state.pending_action.args}) needs human approval.")
        print(f"State saved to {STATE_FILE}. Continue with: python -m agent_release_gate resume --approve|--deny")
        return
    STATE_FILE.unlink(missing_ok=True)
    print(f"\nOutcome: {state.outcome.value}")
    print(f"Reply:   {state.final_message}")


if __name__ == "__main__":
    sys.exit(main())
