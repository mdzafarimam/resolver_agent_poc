"""Offline graph output and completed LangSmith trace tests."""

import asyncio
from unittest.mock import Mock

import pytest
from langchain_core.tracers.langchain import LangChainTracer
from langsmith import Client, tracing_context

from resolver import graph
from resolver.agent import ResolveResult


class RecordingTracer(LangChainTracer):
    def __init__(self):
        super().__init__(client=Mock(spec=Client))
        self.completed = []

    def _persist_run_single(self, run):
        pass

    def _update_run_single(self, run):
        self.completed.append(run.model_copy(deep=True))

    def _persist_run(self, run):
        pass


FAILURES = [
    (
        ResolveResult("text", {}, error="no known placeholders in the text"),
        "no_placeholder",
    ),
    (
        ResolveResult("text", {}, error="missing value", missing_tool="lookup"),
        "missing_input",
    ),
    (
        ResolveResult(
            "text", {}, error="more than 20 tool calls (stopped at `lookup`)"
        ),
        "stopped",
    ),
    (ResolveResult("text", {}, error="timed out after 120 seconds"), "timeout"),
    (ResolveResult("text", {}, error="other failure"), "resolver_error"),
    (RuntimeError("model unavailable"), "exception"),
    (None, "empty_input"),
    (ResolveResult("resolved", {"name": "value"}), None),
]


@pytest.mark.parametrize(
    "factory",
    [
        graph.make_chat_graph,
        graph.make_graph,
        graph.make_dev_graph,
        graph.make_staging_graph,
        graph.make_prod_graph,
    ],
)
@pytest.mark.parametrize("result,kind", FAILURES)
def test_completed_graph_errors(monkeypatch, factory, result, kind):
    is_chat = factory is graph.make_chat_graph
    if result is None and not is_chat:
        return

    async def resolve(text, cfg):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(graph, "resolve_text", resolve)
    tracer = RecordingTracer()
    state = (
        {"messages": [] if result is None else [("human", "text")]}
        if is_chat
        else {"text": "text"}
    )
    with tracing_context(enabled=True):
        if isinstance(result, Exception) and not is_chat:
            with pytest.raises(RuntimeError, match="model unavailable"):
                asyncio.run(factory().ainvoke(state, config={"callbacks": [tracer]}))
        else:
            output = asyncio.run(
                factory().ainvoke(state, config={"callbacks": [tracer]})
            )
            if result is None:
                assert output["error"] == "empty input text"
                assert (
                    output["messages"][-1].content
                    == "I didn't receive any text to resolve."
                )
            elif isinstance(result, Exception):
                assert output["error"] == repr(result)
                assert output["messages"][-1].content == f"Resolver failed: {result!r}"
            else:
                assert output["error"] == result.error
                assert output["values"] == result.values
                assert output["trace"] == result.trace
                assert output["unresolved"] == result.unresolved
                if is_chat:
                    expected = (
                        f"Could not resolve the text: {result.error}"
                        if kind
                        else "Resolved text: resolved"
                    )
                    assert output["messages"][-1].content == expected

    runs = [
        run
        for run in tracer.completed
        if run.name == "resolve" or run.parent_run_id is None
    ]
    assert len(runs) == 2
    for run in runs:
        assert bool(run.error) is bool(kind)
        assert ("resolver_error" in run.tags) is bool(kind)
        if kind:
            assert run.metadata["resolver_error_kind"] == kind
            assert run.metadata["resolver_error"]
        else:
            assert "resolver_error_kind" not in run.metadata


@pytest.mark.parametrize("unavailable", [False, True])
@pytest.mark.parametrize("result,kind", FAILURES)
@pytest.mark.parametrize("chat", [False, True])
def test_nodes_without_tracing(monkeypatch, unavailable, result, kind, chat):
    if result is None and not chat:
        return

    def current_run():
        if unavailable:
            raise RuntimeError("tracing unavailable")
        return None

    async def resolve(text, cfg):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(graph, "get_current_run_tree", current_run)
    monkeypatch.setattr(graph, "resolve_text", resolve)
    node = graph._chat_node if chat else graph._resolve_node
    state = (
        {"messages": [] if result is None else [{"role": "user", "content": "text"}]}
        if chat
        else {"text": "text"}
    )
    if isinstance(result, Exception) and not chat:
        with pytest.raises(RuntimeError, match="model unavailable"):
            asyncio.run(node(state))
    else:
        output = asyncio.run(node(state))
        expected = (
            "empty input text"
            if result is None
            else repr(result)
            if isinstance(result, Exception)
            else result.error
        )
        assert output["error"] == expected
