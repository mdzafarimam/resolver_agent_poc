"""Offline tests: no LLM needed. Run: pytest -q"""

import json
from pathlib import Path

import pytest

from resolver.agent import placeholders_in, substitute
from resolver.config import load_config
from resolver.tools import MissingInput, RunState, build_tools

CFG = load_config(Path(__file__).resolve().parent.parent / "config" / "resolvers.json")


def tools_for(text):
    state = RunState(instruction=text)
    return {t.name: t for t in build_tools(CFG.sources, state)}, state


def test_csv_lookup_and_chaining():
    tools, state = tools_for("employee E102")
    row = json.loads(tools["employee_directory"].invoke({"employee_id": "E102"}))["rows"][0]
    assert row["name"] == "Sara Ahmed"
    # manager_id came from the earlier result, so the model may use it
    mgr = json.loads(tools["employee_directory"].invoke({"employee_id": row["manager_id"]}))
    assert mgr["rows"][0]["name"] == "Marcus Lee"
    assert len(state.trace) == 2


def test_input_not_in_text_or_results_is_refused():
    tools, _ = tools_for("employee E102")
    with pytest.raises(MissingInput):
        tools["employee_directory"].invoke({"employee_id": "E999"})


def test_stored_argument_hidden_and_applied():
    tools, _ = tools_for("dept ENG and OPS")
    assert "status" not in tools["department_directory"].args  # model never sees it
    assert "Engineering" in tools["department_directory"].invoke({"dept_code": "ENG"})
    assert tools["department_directory"].invoke({"dept_code": "OPS"}) == "no matching record"


def test_json_nested_field():
    tools, _ = tools_for("sku P-100")
    row = json.loads(tools["product_catalog"].invoke({"sku": "P-100"}))["rows"][0]
    assert row["specs"]["warranty_months"] == 36


def test_placeholders_and_substitute():
    text = "Hi {{ employee_name }}, {{x}} {{employee_name}}"
    assert placeholders_in(text) == ["employee_name", "x"]
    assert substitute(text, {"employee_name": "Sara", "x": None}) == "Hi Sara, {{x}} Sara"
