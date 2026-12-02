"""LangGraph Platform entry point for the resolver agent.

``langgraph.json`` points each deployed graph name at a factory function in this module.
Each factory builds a tiny ``StateGraph`` with a single node that delegates to
:func:`resolver.agent.resolve_text`, so the existing resolver logic (tools, prompt,
``deepagents`` agent) runs unchanged and is traced in LangSmith like any other graph.

Input state: ``{"text": "...{{placeholders}}..."}``
Output state adds: ``values``, ``unresolved``, ``trace``, ``error``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.runnables.config import ensure_config
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langsmith import get_current_run_tree
from typing_extensions import Annotated

try:
    from .agent import resolve_text
    from .config import load_config
except ImportError:  # pragma: no cover - fallback when loaded without package context
    from resolver.agent import resolve_text
    from resolver.config import load_config

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "resolvers.json"


class ResolverState(TypedDict, total=False):
    text: str
    values: dict[str, str | None]
    unresolved: list[str]
    trace: list[dict]
    error: str | None


class ChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    values: dict[str, str | None]
    unresolved: list[str]
    trace: list[dict]
    error: str | None


def _record_resolver_error(error: str, kind: str) -> None:
    try:
        run = get_current_run_tree()
    except Exception:
        return
    if run is None:
        return
    callbacks = ensure_config().get("callbacks")
    tracers = [
        handler
        for handler in getattr(callbacks, "handlers", [])
        if isinstance(handler, LangChainTracer)
    ]
    while run is not None:
        run.error = error
        run.add_tags(["resolver_error"])
        run.add_metadata({"resolver_error": error, "resolver_error_kind": kind})
        parent = run.parent_run
        # LangChain stores ancestor links in the tracer rather than parent_run.
        if parent is None and run.parent_run_id:
            parent = next(
                (
                    tracer.run_map[str(run.parent_run_id)]
                    for tracer in tracers
                    if str(run.parent_run_id) in tracer.run_map
                ),
                None,
            )
        run = parent


def _result_error_kind(result: Any) -> str:
    if result.error == "no known placeholders in the text":
        return "no_placeholder"
    if result.missing_tool:
        return "missing_input"
    if result.error.startswith("timed out after "):
        return "timeout"
    if (
        result.error.startswith("more than ")
        and "tool calls (stopped at `" in result.error
    ):
        return "stopped"
    return "resolver_error"


async def _resolve_node(state: ResolverState) -> dict[str, Any]:
    try:
        cfg = load_config(DEFAULT_CONFIG_PATH)
        result = await resolve_text(state["text"], cfg)
    except Exception as exc:
        _record_resolver_error(repr(exc), "exception")
        raise
    if result.error:
        _record_resolver_error(result.error, _result_error_kind(result))
    return {
        "text": result.text,
        "values": result.values,
        "unresolved": result.unresolved,
        "trace": result.trace,
        "error": result.error,
    }


def _message_role(msg: Any) -> str | None:
    if isinstance(msg, dict):
        return msg.get("type") or msg.get("role")
    return getattr(msg, "type", None) or getattr(msg, "role", None)


def _message_text(msg: Any) -> str:
    content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Content blocks, e.g. [{"type": "text", "text": "..."}]
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return ""


def _last_human_text(messages: list[Any]) -> str:
    human_roles = {"human", "user"}
    for msg in reversed(messages):
        if _message_role(msg) in human_roles:
            text = _message_text(msg)
            if text:
                return text
    return ""


async def _chat_node(state: ChatState) -> dict[str, Any]:
    messages = state.get("messages", [])
    text = _last_human_text(messages)

    if not text:
        _record_resolver_error("empty input text", "empty_input")
        return {
            "messages": [AIMessage(content="I didn't receive any text to resolve.")],
            "values": {},
            "unresolved": [],
            "trace": [],
            "error": "empty input text",
        }

    cfg = load_config(DEFAULT_CONFIG_PATH)
    try:
        result = await resolve_text(text, cfg)
    except Exception as exc:  # noqa: BLE001 - surface the real cause instead of a generic 500
        _record_resolver_error(repr(exc), "exception")
        return {
            "messages": [AIMessage(content=f"Resolver failed: {exc!r}")],
            "values": {},
            "unresolved": [],
            "trace": [],
            "error": repr(exc),
        }

    if result.error:
        _record_resolver_error(result.error, _result_error_kind(result))
        reply = f"Could not resolve the text: {result.error}"
    elif result.unresolved:
        reply = f"Resolved text: {result.text}\n\nUnresolved placeholders: {', '.join(result.unresolved)}"
    else:
        reply = f"Resolved text: {result.text}"

    return {
        "messages": [AIMessage(content=reply)],
        "values": result.values,
        "unresolved": result.unresolved,
        "trace": result.trace,
        "error": result.error,
    }


def _build_graph():
    builder = StateGraph(ResolverState)
    builder.add_node("resolve", _resolve_node)
    builder.add_edge(START, "resolve")
    builder.add_edge("resolve", END)
    return builder.compile()


def _build_chat_graph():
    builder = StateGraph(ChatState)
    builder.add_node("resolve", _chat_node)
    builder.add_edge(START, "resolve")
    builder.add_edge("resolve", END)
    return builder.compile()


def make_graph(config: dict | None = None):
    """Factory for the ``agent`` graph (LangGraph Platform calls this per deployment)."""
    return _build_graph()


def make_dev_graph(config: dict | None = None):
    return _build_graph()


def make_staging_graph(config: dict | None = None):
    return _build_graph()


def make_prod_graph(config: dict | None = None):
    return _build_graph()


def make_chat_graph(config: dict | None = None):
    """Factory for a chat-compatible graph with a ``messages`` list in its state."""
    return _build_chat_graph()
