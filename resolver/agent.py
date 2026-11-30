"""The resolver agent: a LangChain deep agent that decides which source tools to call to fill the
``{{placeholders}}`` of a text, then Python substitutes the values it returns."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from .config import ResolverConfig, Variable, load_config
from .tools import AttemptStopped, MissingInput, RunState, build_tools

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


# --- What the model replies ----------------------------------------------------------------------


class ResolvedValue(BaseModel):
    placeholder: str = Field(description="The placeholder name, without braces")
    value: str | None = Field(
        None, description="The resolved value as text; null if it could not be found"
    )


class MissingInputReply(BaseModel):
    tool: str = Field(description="The tool that needs the input")
    input: str = Field(description="The input neither the text nor a tool result gave")


class ResolverReply(BaseModel):
    """The agent's final reply."""

    values: list[ResolvedValue] = Field(default_factory=list)
    missing_input: MissingInputReply | None = Field(
        None, description="Set when a tool you needed asks for an input nothing gives"
    )


# --- Prompt --------------------------------------------------------------------------------------


def system_prompt(variables: list[Variable]) -> str:
    lines = [
        "You resolve placeholders in a text. The user message is the text; placeholders look "
        "like {{name}}.",
        "",
        "Placeholders to resolve, with the source tool that holds each and the field to read:",
    ]
    for v in variables:
        lines.append(
            f"- {v.name} ({v.type}): {v.description}. Source tool: `{v.source}`, field: `{v.field}`."
        )
    lines += [
        "",
        "Rules:",
        "- You decide which tools to call, in what order, and how many times. Call only what the "
        "placeholders need.",
        "- Answer only from tool results. Never invent a value.",
        "- A tool input may only be a value written in the text or returned by an earlier tool "
        "call (for example a manager_id read from an earlier result). Chain calls when needed.",
        "- If a tool needs an input you have no such value for, do not call it: reply with "
        "`missing_input` naming the tool and the input.",
        "- Give each value as plain text. date: YYYY-MM-DD. number: digits only, no currency "
        "symbol or thousands separator.",
        "- If a record is not found, set that placeholder's value to null.",
        "Reply with `values`: one entry per placeholder.",
    ]
    return "\n".join(lines)


# --- Run -----------------------------------------------------------------------------------------


@dataclass
class ResolveResult:
    text: str  # the text with every resolved placeholder replaced
    values: dict[str, str | None]
    unresolved: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    error: str | None = None
    missing_tool: str | None = None  # set when `error` is a MissingInput the caller could supply
    missing_field: str | None = None


def placeholders_in(text: str) -> list[str]:
    seen: list[str] = []
    for name in PLACEHOLDER.findall(text):
        if name not in seen:
            seen.append(name)
    return seen


def substitute(text: str, values: dict[str, str | None]) -> str:
    """Replace ``{{name}}`` with its value; a placeholder with no value is left as written."""

    def repl(m: re.Match) -> str:
        value = values.get(m.group(1))
        return m.group(0) if value is None else str(value)

    return PLACEHOLDER.sub(repl, text)


def build_model():
    """The OpenAI chat model, configured from ``.env`` via ``config/config.py``."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config import config as cfg

    if cfg.OPENAI_API_URL:
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_endpoint=cfg.OPENAI_API_URL,
            azure_deployment=cfg.OPENAI_MODEL,
            api_version=cfg.OPENAI_API_VERSION,
            api_key=cfg.OPENAI_API_KEY,
            temperature=0,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=cfg.OPENAI_MODEL, api_key=cfg.OPENAI_API_KEY, temperature=0)


async def resolve_text(
    text: str,
    config: ResolverConfig | str | Path,
    model=None,
    *,
    max_tool_calls: int = 20,
    timeout: float = 120.0,
) -> ResolveResult:
    from deepagents import create_deep_agent

    cfg = config if isinstance(config, ResolverConfig) else load_config(config)
    names = placeholders_in(text)
    unknown = [n for n in names if n not in cfg.variables]
    wanted = [cfg.variables[n] for n in names if n in cfg.variables]
    if not wanted:
        return ResolveResult(text, {}, unresolved=names, error="no known placeholders in the text")

    state = RunState(instruction=text, max_calls=max_tool_calls)
    tools = build_tools(cfg.sources, state)
    agent = create_deep_agent(
        model=model or build_model(),
        tools=tools,
        system_prompt=system_prompt(wanted),
        response_format=ResolverReply,
    )
    error: str | None = None
    missing_tool: str | None = None
    missing_field: str | None = None
    values: dict[str, str | None] = {}
    try:
        result = await asyncio.wait_for(
            agent.ainvoke(
                {"messages": [{"role": "user", "content": text}]},
                config={"recursion_limit": 4 * max_tool_calls + 25},
            ),
            timeout=timeout,
        )
        reply = _reply_of(result)
        if reply.missing_input:
            raise MissingInput(
                reply.missing_input.tool.removeprefix("functions."), reply.missing_input.input
            )
        values = {v.placeholder.strip("{} "): v.value for v in reply.values}
        if not any(values.values()) and (unmet := state.unmet()) is not None:
            raise MissingInput(*unmet)
    except MissingInput as exc:
        error = str(exc)
        missing_tool, missing_field = exc.tool, exc.input
    except AttemptStopped as exc:
        error = str(exc)
    except TimeoutError:
        error = f"timed out after {timeout:g} seconds"

    values = {n: values.get(n) for n in names if n in cfg.variables}
    unresolved = unknown + [n for n, v in values.items() if v is None]
    return ResolveResult(
        text=substitute(text, values),
        values=values,
        unresolved=unresolved,
        trace=state.trace,
        error=error,
        missing_tool=missing_tool,
        missing_field=missing_field,
    )


def _default_ask(tool: str, field: str) -> str:
    return input(f"I need a value for `{field}` (used by `{tool}`): ").strip()


async def resolve_interactive(
    text: str,
    config: ResolverConfig | str | Path,
    model=None,
    *,
    ask=None,
    max_tool_calls: int = 20,
    timeout: float = 120.0,
    max_rounds: int = 5,
) -> ResolveResult:
    """Like :func:`resolve_text`, but when the agent cannot find an input it needs, it asks for
    it (via ``ask``, default a terminal prompt) and retries with that value added as context.

    ``ask`` is called as ``ask(tool, field)`` and must return the value as text, or a falsy
    value (``""``/``None``) to give up and return the last result as-is.
    """
    ask = ask or _default_ask
    extra: list[str] = []
    result: ResolveResult | None = None
    for _ in range(max_rounds):
        augmented = text if not extra else text + "\n\n" + "\n".join(extra)
        result = await resolve_text(
            augmented, config, model, max_tool_calls=max_tool_calls, timeout=timeout
        )
        if not result.missing_tool:
            if extra:
                result.text = substitute(text, result.values)
            return result
        value = ask(result.missing_tool, result.missing_field)
        if not value:
            if extra:
                result.text = substitute(text, result.values)
            return result
        extra.append(f"{result.missing_field}: {value}")
    if result is not None and extra:
        result.text = substitute(text, result.values)
    return result


def _reply_of(result: dict) -> ResolverReply:
    structured = result.get("structured_response")
    if isinstance(structured, ResolverReply):
        return structured
    if isinstance(structured, dict):
        return ResolverReply(**structured)
    content = (result.get("messages") or [None])[-1]
    raw = getattr(content, "content", "")
    try:
        return ResolverReply(**json.loads(raw))
    except (TypeError, ValueError):
        return ResolverReply()
