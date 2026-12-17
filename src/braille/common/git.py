import subprocess
from pathlib import Path

from braille.common.paths import project_root


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info(root: Path | None = None) -> dict:
    root = root or project_root()
    commit = _git(root, "rev-parse", "HEAD")
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status = _git(root, "status", "--porcelain")
    return {
        "commit": commit or "unknown",
        "branch": branch or "unknown",
        "dirty": bool(status),
        "dirty_files": len(status.splitlines()) if status else 0,
    }
