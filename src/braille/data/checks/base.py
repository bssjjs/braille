from dataclasses import dataclass, field

import pandas as pd

LEVEL_ORDER = {"ok": 0, "info": 1, "warning": 2, "error": 3}


@dataclass
class CheckContext:
    info: pd.DataFrame
    classes: list[str]
    source: str = "dataset"


@dataclass
class CheckReport:
    name: str
    level: str
    summary: str
    counts: dict = field(default_factory=dict)
    findings: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "level": self.level,
            "summary": self.summary,
            "counts": self.counts,
            "findings": self.findings,
        }


def worst(levels: list[str]) -> str:
    return max(levels, key=lambda x: LEVEL_ORDER[x], default="ok")


def finding(path: str, level: str, message: str, suggestion: str = "", **extra) -> dict:
    row = {"path": path, "level": level, "message": message}
    if suggestion:
        row["suggestion"] = suggestion
    row.update(extra)
    return row
