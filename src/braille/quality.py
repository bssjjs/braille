"""Single quality gate: ruff format check, ruff lint, pytest."""

import subprocess
import sys
from pathlib import Path

from braille.common.errors import BrailleError

GATE_STEPS = (
    ("格式检查", [sys.executable, "-m", "ruff", "format", "--check", "."]),
    ("静态检查", [sys.executable, "-m", "ruff", "check", "."]),
    ("测试", [sys.executable, "-m", "pytest", "-q"]),
)


def run_gate(root: Path) -> int:
    for name, command in GATE_STEPS:
        print(f"== {name}: {' '.join(command[2:])}", flush=True)
        result = subprocess.run(command, cwd=root, check=False)
        if result.returncode != 0:
            raise BrailleError(f"质量门失败：{name}（退出码 {result.returncode}）")
    print("质量门通过：格式、静态检查、测试全部通过")
    return 0
