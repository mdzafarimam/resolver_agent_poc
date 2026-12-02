"""Offline resolver tests using the real agent with scripted model replies."""

import asyncio
import json
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from resolver.agent import ResolverReply, _reply_of, resolve_text
from resolver.config import load_config

CFG = load_config(Path(__file__).resolve().parent.parent / "config" / "resolvers.json")


class ResolverModel(FakeMessagesListChatModel):
    offered: list[list[dict]] = Field(default_factory=list)

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        self.offered.append([convert_to_openai_tool(tool) for tool in tools])
        return self


def tool_call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": name}])


def reply(**kwargs):
    return tool_call("ResolverReply", **kwargs)


def test_only_source_tools_and_structured_reply():
    model = ResolverModel(
        responses=[
            tool_call("employee_directory", employee_id="E102"),
            reply(values=[{"placeholder": "employee_name", "value": "Sara Ahmed"}]),
        ]
    )
    result = asyncio.run(resolve_text("E102: {{employee_name}}", CFG, model))
    assert result.text == "E102: Sara Ahmed"
    assert result.error is None
    assert result.unresolved == []
    assert model.offered
    for tools in model.offered:
        assert {tool["function"]["name"] for tool in tools} == {
            *CFG.sources,
            "ResolverReply",
        }


def test_employee_to_department_chaining():
    model = ResolverModel(
        responses=[
            tool_call("employee_directory", employee_id="E102"),
            tool_call("department_directory", dept_code="ENG"),
            reply(values=[{"placeholder": "department_name", "value": "Engineering"}]),
        ]
    )
    result = asyncio.run(resolve_text("E102: {{department_name}}", CFG, model))
    assert result.text == "E102: Engineering"
    assert result.error is None
    assert [entry["tool"] for entry in result.trace] == [
        "employee_directory",
        "department_directory",
    ]
    assert json.loads(result.trace[0]["result"])["rows"][0]["dept_code"] == "ENG"


@pytest.mark.parametrize(
    "structured",
    [
        ResolverReply(values=[{"placeholder": "employee_name", "value": "Sara Ahmed"}]),
        {"values": [{"placeholder": "employee_name", "value": "Sara Ahmed"}]},
    ],
)
def test_structured_response_parsing(structured):
    result = _reply_of({"structured_response": structured})
    assert isinstance(result, ResolverReply)
    assert result.values[0].value == "Sara Ahmed"


@pytest.mark.parametrize(
    "response",
    [
        tool_call("employee_directory", employee_id="E999"),
        reply(
            missing_input={
                "tool": "functions.employee_directory",
                "input": "employee_id",
            }
        ),
        reply(values=[]),
    ],
)
def test_missing_input(response):
    model = ResolverModel(responses=[response])
    result = asyncio.run(resolve_text("Hello {{employee_name}}", CFG, model))
    assert result.missing_tool == "employee_directory"
    assert result.missing_field == "employee_id"
    assert result.error == (
        "`employee_directory` needs `employee_id`, which neither the text nor a tool result gives"
    )
    assert result.unresolved == ["employee_name"]
    assert result.trace == []


def test_stopped_attempt():
    model = ResolverModel(
        responses=[
            tool_call("employee_directory", employee_id="E102"),
            tool_call("department_directory", dept_code="ENG"),
        ]
    )
    result = asyncio.run(
        resolve_text("E102: {{employee_name}}", CFG, model, max_tool_calls=1)
    )
    assert result.error == "more than 1 tool calls (stopped at `department_directory`)"
    assert len(result.trace) == 1
    assert result.unresolved == ["employee_name"]


def test_timeout():
    model = ResolverModel(responses=[reply(values=[])], sleep=0.05)
    result = asyncio.run(
        resolve_text("E102: {{employee_name}}", CFG, model, timeout=0.001)
    )
    assert result.error == "timed out after 0.001 seconds"
    assert result.text == "E102: {{employee_name}}"
    assert result.unresolved == ["employee_name"]


def test_recursion_limit(monkeypatch):
    import langchain.agents

    create_agent = langchain.agents.create_agent
    configs = []

    def tracked_agent(**kwargs):
        agent = create_agent(**kwargs)
        ainvoke = agent.ainvoke

        async def invoke(inputs, config):
            configs.append(config)
            result = await ainvoke(inputs, config=config)
            assert isinstance(result["structured_response"], ResolverReply)
            return result

        monkeypatch.setattr(agent, "ainvoke", invoke)
        return agent

    monkeypatch.setattr(langchain.agents, "create_agent", tracked_agent)
    model = ResolverModel(responses=[reply(values=[])])
    asyncio.run(resolve_text("E102: {{employee_name}}", CFG, model, max_tool_calls=3))
    assert configs == [{"recursion_limit": 37}]
