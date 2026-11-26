"""CLI: the interrupt survives a process boundary (state saved to a file, resumed by a new command)."""

from pathlib import Path

import pytest

from agent_release_gate.__main__ import STATE_FILE, main


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_run_pauses_then_resume_approves(capsys):
    assert main(["run", "--customer", "C001", "--order", "A1003", "--amount", "800"]) == 0
    assert "PAUSED" in capsys.readouterr().out
    assert STATE_FILE.exists()

    assert main(["resume", "--approve", "--reviewer", "maria"]) == 0
    out = capsys.readouterr().out
    assert "Outcome: refunded" in out
    assert "card ending in 1111" in out
    assert not STATE_FILE.exists()


def test_run_small_refund_completes_without_pause(capsys):
    assert main(["run", "--customer", "C001", "--order", "A1001", "--amount", "50"]) == 0
    assert "Outcome: refunded" in capsys.readouterr().out


def test_gate_exit_code_is_the_release_decision(capsys):
    config = str(Path(__file__).parents[1] / "gate.yaml")
    assert main(["gate", "--planner", "scripted", "--config", config]) == 0
    assert main(["gate", "--planner", "drifted", "--config", config]) == 1
    assert "VERDICT: BLOCK" in capsys.readouterr().out
