"""Tools for the resolver agent: one LangChain tool per configured data source.

Which method backs a tool follows the source ``type`` (``_GENERIC``): a CSV source runs
:func:`csv_lookup`, a JSON source :func:`json_lookup`. Adding a type = adding one function and one
registry entry.

Same rules as the reference ``tools.py``:

* A source's ``arguments`` are fixed: sent as stored, never shown to the model.
* The model is offered only the *required* inputs the stored arguments leave out, and may give a
  value only if the instruction (the user text) or an earlier tool result states it
  (:meth:`AttemptState.knows`). Otherwise :class:`MissingInput` stops the run. That is what lets
  one call's result feed the next (employee -> manager_id -> manager).
* A failing call is told to the model as the tool's result, not raised.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import Field, create_model

from .config import DataSource

RESULT_LIMIT = 20_000
ROW_LIMIT = 50


class CallError(ValueError):
    """A call that cannot be made, in words safe to tell the model."""


class AttemptStopped(Exception):
    """Ends the run; the message is reported as the error."""


class MissingInput(AttemptStopped):
    def __init__(self, tool: str, name: str):
        super().__init__(f"`{tool}` needs `{name}`, which neither the text nor a tool result gives")
        self.tool = tool
        self.input = name


@dataclass
class RunState:
    """What one run's tools share: the instruction text, every result so far, a trace."""

    instruction: str
    max_calls: int = 20
    results: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)  # [{tool, arguments, result}]
    calls: int = 0
    needs: dict[str, list[str]] = field(default_factory=dict)
    called: set[str] = field(default_factory=set)

    def unmet(self) -> tuple[str, str] | None:
        for tool, missing in self.needs.items():
            if missing and tool not in self.called:
                return tool, missing[0]
        return None

    def knows(self, value: Any) -> bool:
        text = str(value).strip().lower()
        if not text:
            return False
        return text in self.instruction.lower() or any(text in r.lower() for r in self.results)

    def count_call(self, tool: str) -> None:
        self.calls += 1
        if self.calls > self.max_calls:
            raise AttemptStopped(f"more than {self.max_calls} tool calls (stopped at `{tool}`)")


# --- Arguments rule (pure) -----------------------------------------------------------------------


def missing_required(schema: dict | None, stored: dict) -> list[str]:
    return [n for n in (schema or {}).get("required", []) if n not in (stored or {})]


def merge_arguments(
    tool: str, stored: dict, from_model: dict, missing: list[str], state: RunState
) -> dict:
    supplied = {}
    for name in missing:
        value = from_model.get(name)
        if value is None or not state.knows(value):
            raise MissingInput(tool, name)
        supplied[name] = value
    return {**supplied, **(stored or {})}


_TYPES = {"string": str, "integer": int, "number": float, "boolean": bool}
_FILL_RULE = (
    "Only a value stated in the instruction or returned by an earlier tool call; "
    "do not call the tool if you have neither."
)


def args_model(name: str, schema: dict | None, missing: list[str]):
    """The input the model is offered: only the missing required inputs."""
    props = (schema or {}).get("properties", {})
    fields = {}
    for n in missing:
        spec = props.get(n, {})
        desc = spec.get("description")
        fields[n] = (
            _TYPES.get(spec.get("type"), str),
            Field(..., description=f"{desc}. {_FILL_RULE}" if desc else _FILL_RULE),
        )
    safe = re.sub(r"\W", "_", name)
    return create_model(f"{safe}_input", **fields)


# --- Generic methods, one per source type --------------------------------------------------------


def _dig(record: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        if not isinstance(record, dict) or part not in record:
            return None
        record = record[part]
    return record


def _filter(records: list[dict], match: dict, arguments: dict) -> list[dict]:
    """Keep records whose column equals the call's value (case-insensitive) for every ``match``
    entry (input name -> column) whose input the call gives."""
    filters = {col: arguments[inp] for inp, col in match.items() if inp in arguments}
    if not filters:
        raise CallError("no lookup input was given")
    return [
        r
        for r in records
        if all(
            str(_dig(r, col) if _dig(r, col) is not None else "").strip().lower()
            == str(val).strip().lower()
            for col, val in filters.items()
        )
    ]


def csv_lookup(source: DataSource, arguments: dict) -> list[dict]:
    with source.path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return _filter(rows, source.definition.get("match", {}), arguments)


def json_lookup(source: DataSource, arguments: dict) -> list[dict]:
    data = json.loads(source.path.read_text(encoding="utf-8"))
    records_path = source.definition.get("records_path")
    records = _dig(data, records_path) if records_path else data
    if not isinstance(records, list):
        raise CallError("the JSON source has no list of records at its records_path")
    return _filter(records, source.definition.get("match", {}), arguments)


_GENERIC = {"csv": csv_lookup, "json": json_lookup}


def run_source(source: DataSource, arguments: dict) -> str:
    method = _GENERIC.get(source.type)
    if method is None:
        raise CallError(f"source type `{source.type}` is not supported")
    hits = method(source, arguments)[:ROW_LIMIT]
    if not hits:
        return "no matching record"
    return json.dumps({"matches": len(hits), "rows": hits}, default=str)[:RESULT_LIMIT]


# --- Tools ---------------------------------------------------------------------------------------


def _tool(source: DataSource, state: RunState) -> BaseTool:
    name = source.code
    missing = missing_required(source.request_schema, source.arguments)
    state.needs[name] = missing

    def call(**from_model) -> str:
        arguments = merge_arguments(name, source.arguments, from_model, missing, state)
        state.called.add(name)
        state.count_call(name)
        try:
            result = run_source(source, arguments)
        except AttemptStopped:
            raise
        except Exception as exc:  # noqa: BLE001 -- told to the model, which may still answer
            result = f"error: {exc}" if isinstance(exc, CallError) else (
                f"error: the call to `{name}` failed ({type(exc).__name__})"
            )
        state.results.append(result)
        state.trace.append({"tool": name, "arguments": arguments, "result": result})
        return result

    return StructuredTool.from_function(
        func=call,
        name=name,
        description=source.description,
        args_schema=args_model(name, source.request_schema, missing),
    )


def build_tools(sources: dict[str, DataSource], state: RunState) -> list[BaseTool]:
    """One tool per configured source, named by its code."""
    return [_tool(s, state) for s in sources.values()]
