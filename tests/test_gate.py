from pathlib import Path

import pytest

from braille.cli import build_parser
from braille.common.errors import BrailleError
from braille.quality import GATE_STEPS, run_gate


def test_gate_parser():
    args = build_parser().parse_args(["gate"])
    assert args.command == "gate"


def test_gate_runs_every_step(monkeypatch):
    calls = []

    def fake_run(command, cwd=None, check=False):
        calls.append((command, cwd))
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr("braille.quality.subprocess.run", fake_run)
    assert run_gate(Path(".")) == 0
    assert [c[0][2] for c in calls] == ["ruff", "ruff", "pytest"]
    assert calls[0][0][3:5] == ["format", "--check"]


def test_gate_stops_on_failure(monkeypatch):
    def fake_run(command, cwd=None, check=False):
        return type("Result", (), {"returncode": 1})()

    monkeypatch.setattr("braille.quality.subprocess.run", fake_run)
    with pytest.raises(BrailleError, match="质量门失败"):
        run_gate(Path("."))
    assert len(GATE_STEPS) == 3
