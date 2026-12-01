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

from langgraph.graph import END, START, StateGraph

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


async def _resolve_node(state: ResolverState) -> dict[str, Any]:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    result = await resolve_text(state["text"], cfg)
    return {
        "text": result.text,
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


def make_graph(config: dict | None = None):
    """Factory for the ``agent`` graph (LangGraph Platform calls this per deployment)."""
    return _build_graph()


def make_dev_graph(config: dict | None = None):
    return _build_graph()


def make_staging_graph(config: dict | None = None):
    return _build_graph()


def make_prod_graph(config: dict | None = None):
    return _build_graph()
