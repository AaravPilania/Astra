"""Golden test suite schema and loaders."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GoldenCase:
    id: str
    question: str
    context: str | None = None
    expect_json: bool = False
    format_expect: dict[str, Any] | None = None
    slice: str = "default"
    reference: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GoldenSuite:
    name: str
    description: str
    cases: list[GoldenCase]
    source: str = ""
    version: str = "1"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "version": self.version,
            "cases": [c.to_dict() for c in self.cases],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GoldenSuite":
        cases = [GoldenCase(**{k: v for k, v in c.items() if k in GoldenCase.__dataclass_fields__}) for c in data["cases"]]
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            cases=cases,
            source=data.get("source", ""),
            version=str(data.get("version", "1")),
        )

    @classmethod
    def load(cls, path: str | Path) -> "GoldenSuite":
        path = Path(path)
        data = json.loads(path.read_text())
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
