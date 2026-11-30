"""Loads the JSON configuration: which data sources exist and which variables they resolve."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataSource:
    code: str
    type: str  # "csv" | "json"
    description: str
    path: Path  # absolute
    definition: dict = field(default_factory=dict)
    request_schema: dict = field(default_factory=dict)
    arguments: dict = field(default_factory=dict)  # fixed inputs, never shown to the model


@dataclass(frozen=True)
class Variable:
    name: str
    type: str
    description: str
    source: str  # DataSource.code
    field: str  # column / dotted key to read from the matched record


@dataclass(frozen=True)
class ResolverConfig:
    sources: dict[str, DataSource]
    variables: dict[str, Variable]


def load_config(path: str | Path) -> ResolverConfig:
    """Read ``resolvers.json``. Source paths are relative to the project root (the config's
    parent folder's parent)."""
    path = Path(path).resolve()
    root = path.parent.parent
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    sources = {}
    for s in raw["data_sources"]:
        sources[s["code"]] = DataSource(
            code=s["code"],
            type=s["type"].lower(),
            description=s.get("description", s["code"]),
            path=(root / s["connection"]["path"]).resolve(),
            definition=s.get("definition", {}),
            request_schema=s.get("request_schema", {}),
            arguments=s.get("arguments", {}),
        )
    variables = {}
    for v in raw["variables"]:
        if v["source"] not in sources:
            raise ValueError(f"variable `{v['name']}` names unknown source `{v['source']}`")
        variables[v["name"]] = Variable(
            name=v["name"],
            type=v.get("type", "string"),
            description=v.get("description", ""),
            source=v["source"],
            field=v["field"],
        )
    return ResolverConfig(sources, variables)
