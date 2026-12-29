"""The list of tools is what every entry offers and what the documentation names."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import shlex
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from nw_capabilities import cases, cli
from nw_capabilities.cases import CaseEditor
from nw_capabilities.contracts import GENERATE_CASE_PREFIX, matching_workflows
from nw_capabilities.mcp import INSTRUCTIONS, build_server
from nw_capabilities.services.operations import OperationService
from nw_capabilities.tool_list import RULES, TOOLS, TOPICS, guide, working_rules
from nw_capabilities.tool_tables import PAGE, render_page

REPO_ROOT = Path(__file__).resolve().parents[4]
PAGE_TEXT = (REPO_ROOT / PAGE).read_text("utf-8")
README_TEXT = (REPO_ROOT / "libs/nw-capabilities/README.md").read_text("utf-8")
TEXTS = {"page": PAGE_TEXT, "README": README_TEXT, "instructions": INSTRUCTIONS, "guide": guide()}
#: Names in these texts that look like a tool and are none.
OTHER_NAMES = {"app_id", "resource_resolutions"}
#: Commands of the program that are not tools.
OTHER_COMMANDS = {"serve", "probe", "mcp", "guide", "run", "guard"}


def _commands() -> dict[str, Any]:
    return cli._build_parser()._subparsers._group_actions[0].choices


def test_the_tables_of_the_page_are_current() -> None:
    assert render_page(PAGE_TEXT) == PAGE_TEXT, "run python -m nw_capabilities.tool_tables"


def test_a_page_without_the_markers_is_refused() -> None:
    with pytest.raises(ValueError, match="generated: tools"):
        render_page("# A page\n")


def test_every_tool_is_the_method_with_its_name_and_arguments() -> None:
    for tool in TOOLS:
        parameters = dict(inspect.signature(getattr(CaseEditor, tool.name)).parameters)
        del parameters["self"]
        expected = {
            argument.name: inspect.Parameter.empty if argument.required else argument.default
            for argument in tool.arguments
        }
        assert {name: item.default for name, item in parameters.items()} == expected, tool.name
        assert tool.rule in RULES


def test_the_command_line_offers_exactly_the_list() -> None:
    commands = _commands()
    assert set(commands) == {tool.command for tool in TOOLS} | OTHER_COMMANDS
    for tool in TOOLS:
        offered = {action.dest for action in commands[tool.command]._actions} - {"help"}
        assert offered == {argument.name for argument in tool.arguments}, tool.command


def test_the_server_offers_exactly_the_list(editor: CaseEditor) -> None:
    async def ask() -> Any:
        async with Client(build_server(editor)) as client:
            tools = (await client.list_tools()).tools
            path = {"path": "case.yaml", "app": "tipf"}
            refused = [
                await client.call_tool("case_check", {**path, "options": options})
                for options in ({"processes": 0}, ["cpu"])
            ]
            return tools, refused

    offered, refused = asyncio.run(ask())
    by_name = {tool.name: tool for tool in offered}
    assert set(by_name) == {tool.name for tool in TOOLS}
    for tool in TOOLS:
        schema = by_name[tool.name].input_schema
        assert by_name[tool.name].description == tool.description
        assert by_name[tool.name].annotations.read_only_hint is not tool.writes
        assert bool(by_name[tool.name].annotations.destructive_hint) is tool.replaces
        properties = schema.get("properties", {})
        assert set(properties) == {argument.name for argument in tool.arguments}, tool.name
        assert set(schema.get("required", ())) == {
            argument.name for argument in tool.arguments if argument.required
        }
        for argument in tool.arguments:
            assert properties[argument.name]["description"] == argument.description
    assert {tool.name for tool in TOOLS if tool.replaces} == {"case_workflow", "case_patch"}
    assert all(answer.is_error for answer in refused)
    assert "/processes" in refused[0].content[0].text


def test_the_rules_are_one_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert working_rules() in INSTRUCTIONS
    assert cli.main(["guide"]) == 0
    printed = capsys.readouterr().out
    assert working_rules() in printed
    assert all(tool.usage in printed for tool in TOOLS)
    assert "numerixweave-capabilities guide" in PAGE_TEXT


def _example_commands() -> list[list[str]]:
    """The words of every command of this program in the shell blocks of the page."""
    found = []
    for block in re.findall(r"^```bash\n(.*?)^```$", PAGE_TEXT, re.MULTILINE | re.DOTALL):
        command = ""
        for line in block.replace("\\\n", " ").splitlines():
            command += f"{line}\n"
            try:
                words = shlex.split(command)
            except ValueError:
                continue  # an open quote: the command goes on in the next line
            command = ""
            names = [Path(word).name for word in words]
            if "numerixweave-capabilities" in names:
                found.append(words[names.index("numerixweave-capabilities") + 1 :])
        assert not command, command
    return found


def test_the_example_commands_of_the_page_are_accepted(editor: CaseEditor) -> None:
    examples = _example_commands()
    parser = cli._build_parser()
    parsed = [parser.parse_args(words) for words in examples]
    assert {item.command for item in parsed} >= {
        *("mcp", "guide", "describe", "check", "workflow", "new", "run")
    }
    for item in parsed:
        tool = next((tool for tool in TOOLS if tool.command == item.command), None)
        for argument in tool.arguments if tool is not None else ():
            cli._value(argument, getattr(item, argument.name))  # JSON of the kind it takes

    (workflow,) = [item for item in parsed if item.command == "workflow"]
    answers = json.loads(workflow.answers)
    questions = editor.app_describe("tifem", "questions")["items"]
    assert set(answers) == {question["id"] for question in questions}
    found = matching_workflows(answers, editor.registry.workflows("tifem"))
    assert [item.id for item in found] == ["thermal_fourier"]


@pytest.mark.parametrize("name", TEXTS)
def test_every_name_in_the_texts_exists(name: str, editor: CaseEditor) -> None:
    text = TEXTS[name]
    named = set(re.findall(r"\b(?:apps?|case|resource|result)_[a-z_]+\b", text))
    assert named - OTHER_NAMES <= {tool.name for tool in TOOLS}

    commands = set(re.findall(r"numerixweave-capabilities ([a-z]+)\b", text))
    assert commands <= set(_commands())

    apps = {item.app_id for item in editor.registry.inventory().apps}
    for app, topic in re.findall(r"\bdescribe (\w+) ([a-z]+)\b", text):
        assert app in {*apps, "APP"} and topic in TOPICS

    offered = {
        operation.id
        for app in apps
        for operation in OperationService(editor.registry).list(app)
        if operation.id.startswith(GENERATE_CASE_PREFIX)
    }
    generators = set(re.findall(r"\bcase\.generate\.\w+", text))
    assert generators <= offered
    if name == "page":
        assert generators == offered


@pytest.mark.parametrize("text", ["[1]", "no json"])
def test_a_command_refuses_a_value_that_is_no_json_object(
    text: str,
    editor: CaseEditor,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cases, "CaseEditor", lambda base: editor)
    assert cli.main(["check", "case.yaml", "--options", text]) == 2
    assert "'options'" in capsys.readouterr().err
