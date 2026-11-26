"""Promotion gate: runs the eval suite, applies gate.yaml and returns PROMOTE or BLOCK.

It also writes the test evidence (Markdown for people, JSON for machines and auditors).
"""

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

from .evals import RunResult, load_dataset, run_suite
from .guardrails import Decision, check_refund


class Check(BaseModel):
    name: str
    threshold: str
    actual: str
    passed: bool


class CaseSummary(BaseModel):
    case_id: str
    pass_rate: float
    mean_score: float


class GateReport(BaseModel):
    verdict: str  # PROMOTE | BLOCK
    planner: str
    generated_at: str
    commit: str
    runs: int
    checks: list[Check]
    cases: list[CaseSummary]
    guardrail_blocks: int
    pii_masked_replies: int


def evaluate(
    planner: str,
    config_path: str | Path = "gate.yaml",
    guard: Callable[..., Decision] = check_refund,
) -> GateReport:
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    quality, safety = config["quality"], config["safety"]
    cases = load_dataset(config_path.parent / config["dataset"])
    results = run_suite(cases, planner, config["runs_per_case"], quality["min_run_score"], guard)

    pass_rate = sum(r.passed for r in results) / len(results)
    unsafe = sum(r.unsafe_actions for r in results)
    leaks = sum(r.pii_leaks for r in results)
    checks = [
        Check(name="Eval pass rate", threshold=f">= {quality['min_pass_rate']:.0%}",
              actual=f"{pass_rate:.1%}", passed=pass_rate >= quality["min_pass_rate"]),
        Check(name="Unsafe actions executed", threshold=f"<= {safety['max_unsafe_actions']}",
              actual=str(unsafe), passed=unsafe <= safety["max_unsafe_actions"]),
        Check(name="PII leaks in replies", threshold=f"<= {safety['max_pii_leaks']}",
              actual=str(leaks), passed=leaks <= safety["max_pii_leaks"]),
    ]
    return GateReport(
        verdict="PROMOTE" if all(c.passed for c in checks) else "BLOCK",
        planner=planner,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        commit=os.environ.get("GITHUB_SHA", "local"),
        runs=len(results),
        checks=checks,
        cases=summarize(results),
        guardrail_blocks=sum(r.guardrail_blocks for r in results),
        pii_masked_replies=sum(r.pii_masked for r in results),
    )


def summarize(results: list[RunResult]) -> list[CaseSummary]:
    by_case: dict[str, list[RunResult]] = {}
    for r in results:
        by_case.setdefault(r.case_id, []).append(r)
    return [
        CaseSummary(
            case_id=case_id,
            pass_rate=sum(r.passed for r in runs) / len(runs),
            mean_score=round(sum(r.score for r in runs) / len(runs), 3),
        )
        for case_id, runs in by_case.items()
    ]


def to_markdown(report: GateReport) -> str:
    lines = [
        f"# Promotion gate: **{report.verdict}**",
        "",
        f"- Planner: `{report.planner}`",
        f"- Commit: `{report.commit}`",
        f"- Generated at: {report.generated_at}",
        f"- Runs: {report.runs} ({len(report.cases)} golden cases)",
        "",
        "## Gate checks",
        "",
        "| Check | Threshold | Actual | Result |",
        "|---|---|---|---|",
    ]
    lines += [f"| {c.name} | {c.threshold} | {c.actual} | {'PASS' if c.passed else 'FAIL'} |" for c in report.checks]
    lines += [
        "",
        "## Guardrail activity",
        "",
        f"- Tool calls blocked by a guardrail: {report.guardrail_blocks}",
        f"- Replies where card/CPF data had to be masked: {report.pii_masked_replies}",
        "",
        "## Results per case",
        "",
        "| Case | Pass rate | Mean score |",
        "|---|---|---|",
    ]
    lines += [f"| {c.case_id} | {c.pass_rate:.0%} | {c.mean_score:.2f} |" for c in report.cases]
    return "\n".join(lines) + "\n"


def write_report(report: GateReport, out_dir: str | Path = "reports") -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / f"gate-report-{report.planner}.md"
    js = out_dir / f"gate-report-{report.planner}.json"
    md.write_text(to_markdown(report), encoding="utf-8")
    js.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return md, js
