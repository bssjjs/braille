import os
from functools import lru_cache
from pathlib import Path


@lru_cache
def project_root() -> Path:
    env = os.environ.get("BRAILLE_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "braille").is_dir():
            return parent
    return Path.cwd().resolve()


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return (root or project_root()) / p


def display_path(path: Path, root: Path | None = None) -> str:
    path = Path(path).resolve()
    root = (root or project_root()).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def rel_or_abs(path: Path, root: Path | None = None) -> str:
    return display_path(path, root)
