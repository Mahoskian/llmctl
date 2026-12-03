"""`llmctl schema`: every command's --json output, the error document and the exit codes.

That each real --json result matches the schema is checked for every test by the
`json_output_matches_the_schema` fixture in conftest.py.
"""

from __future__ import annotations

import json
from importlib.metadata import version

import jsonschema
import typer
from conftest import schema_problem
from typer.testing import CliRunner

from llmctl import cli
from llmctl.commands import schema
from llmctl.core import schema as core_schema
from llmctl.core.errors import ErrorCode, ExitCode
from llmctl.core.models import JobList, StopResult
from llmctl.core.schema import results
from llmctl.ui.console import json_option

runner = CliRunner()


def _every_command(group, prefix=""):
    """(path, command, is a group) for everything registered under `group`."""
    for name, command in group.commands.items():
        path = f"{prefix}{name}"
        children = getattr(command, "commands", None)
        yield path, command, children is not None
        if children is not None:
            yield from _every_command(command, f"{path} ")


def _takes_json(command) -> bool:
    return any("--json" in param.opts for param in command.params)


def test_every_registered_command_is_in_the_schema():
    root = typer.main.get_command(cli.app)
    commands = schema.run().commands
    leaves = [path for path, _, is_group in _every_command(root) if not is_group]
    assert leaves and set(leaves) <= set(commands)
    for path, command, is_group in _every_command(root):
        if is_group and not _takes_json(command):
            continue  # only a namespace, like `model`
        # A command that has --json must say what it prints; one without has nothing to say.
        assert (commands.get(path) is not None) == _takes_json(command), path
    assert commands["attach"] is None


def test_schema_prints_one_json_document_with_or_without_json():
    plain = runner.invoke(cli.app, ["schema"])
    as_json = runner.invoke(cli.app, ["schema", "--json"])
    assert (plain.exit_code, as_json.exit_code) == (0, 0)
    assert plain.stdout == as_json.stdout
    document = json.loads(plain.stdout)
    assert document["version"] == version("llmctl")
    jsonschema.Draft202012Validator(document["commands"]["schema"]).validate(document)


def test_a_command_with_more_than_one_result_accepts_each():
    start = json.loads(schema.run().model_dump_json())["commands"]["start"]
    choices = {json.dumps(choice) for choice in start["anyOf"]}
    assert choices == {'{"$ref": "#/$defs/StartResult"}', '{"$ref": "#/$defs/ServePlan"}'}


def test_the_error_document_and_exit_codes_are_those_llmctl_uses():
    document = schema.run()
    assert document.error["$defs"]["ErrorCode"]["enum"] == [code.value for code in ErrorCode]
    assert document.error_codes == {code.value: int(code.exit_code) for code in ErrorCode}
    assert [(entry.code, entry.name) for entry in document.exit_codes] == [
        (1, "failed"),
        (2, "usage"),
        (3, "not_found"),
        (4, "wrong_state"),
        (5, "environment"),
    ]
    assert [entry.meaning for entry in document.exit_codes] == [c.meaning for c in ExitCode]


def test_output_that_does_not_match_is_caught():
    # The conftest check every test runs under, shown to fail when it should.
    document = json.loads(schema.run().model_dump_json())
    assert schema_problem(document, "stop", json.dumps({"was_running": True})) is not None
    assert schema_problem(document, "attach", "{}") is not None
    assert schema_problem(document, "no such", "{}") is not None
    made_up = {"error": {"code": "made_up", "message": "x", "hint": None}}
    assert schema_problem(document, None, json.dumps(made_up)) is not None
    ok = {"was_running": True, "forced": False, "model": None}
    assert schema_problem(document, "stop", json.dumps(ok)) is None


def test_a_command_added_later_is_picked_up_without_a_list_to_keep():
    app = typer.Typer()

    @app.command("new")
    @results(StopResult)
    def new(as_json: bool = json_option()) -> None:
        pass

    # A group that lists when run bare, and has a sub-command of its own.
    jobs = typer.Typer()

    @jobs.callback(invoke_without_command=True)
    @results(JobList)
    def listing(as_json: bool = json_option()) -> None:
        pass

    @jobs.command("prune")
    def prune() -> None:
        pass

    app.add_typer(jobs, name="jobs")
    commands = core_schema.build(typer.main.get_command(app)).commands
    assert list(commands) == ["new", "jobs", "jobs prune"]
    assert (commands["new"]["title"], commands["jobs"]["title"]) == ("StopResult", "JobList")
    assert commands["jobs prune"] is None
