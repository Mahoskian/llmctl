"""`llmctl schema`: every command's --json output, the error document and the exit codes.

That each real --json result matches the schema is checked for every test by the
`json_output_matches_the_schema` fixture in conftest.py.
"""

from __future__ import annotations

import json
import shutil
from importlib.metadata import version

import jsonschema
import pytest
import typer
from conftest import schema_problem
from typer.testing import CliRunner

from llmctl import cli
from llmctl.commands import schema
from llmctl.core import schema as core_schema
from llmctl.core.config import config_path
from llmctl.core.errors import ErrorCode, ExitCode
from llmctl.core.models import JobList, StopResult
from llmctl.core.schema import results, streams
from llmctl.ui.console import json_option, stream_option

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


def test_each_schema_names_the_draft_it_follows():
    document = json.loads(schema.run().model_dump_json())
    schemas = [s for s in document["commands"].values() if s is not None] + [document["error"]]
    for each in schemas:
        assert each["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert jsonschema.validators.validator_for(each) is jsonschema.Draft202012Validator
        jsonschema.Draft202012Validator.check_schema(each)


def test_a_command_with_more_than_one_result_accepts_each():
    start = json.loads(schema.run().model_dump_json())["commands"]["start"]
    choices = {json.dumps(choice) for choice in start["anyOf"]}
    assert choices == {
        '{"$ref": "#/$defs/StartResult"}',
        '{"$ref": "#/$defs/ServePlan"}',
        '{"$ref": "#/$defs/RouterPlan"}',
    }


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
    event = json.dumps({"event": {"type": "system"}})
    assert schema_problem(document, "harness ask", event, stream=True) is None
    assert schema_problem(document, "harness ask", event) is not None  # not its --json result
    assert schema_problem(document, "stop", event, stream=True) is not None  # stop has no stream
    assert schema_problem(document, "harness ask", '{"result": {}}', stream=True) is not None


def test_the_commands_that_stream_say_with_which_option_and_what_each_line_is():
    document = json.loads(schema.run().model_dump_json())
    streams = document["streams"]
    assert {path: stream["option"] for path, stream in streams.items()} == {
        "harness ask": "--stream",
        "harness result": "--follow",
    }
    lines = {"StreamJob", "StreamEvent", "StreamResult"}
    for stream in streams.values():
        choices = {json.dumps(choice) for choice in stream["line"]["anyOf"]}
        assert choices == {json.dumps({"$ref": f"#/$defs/{name}"}) for name in lines}
        jsonschema.Draft202012Validator.check_schema(stream["line"])
        assert stream["line"]["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    # Each is an option the command really has.
    for path, command in core_schema.commands(typer.main.get_command(cli.app)):
        if path in streams:
            options = {opt for param in command.params for opt in param.opts}
            assert streams[path]["option"] in options


def test_a_streaming_option_is_named_once_where_it_is_made():
    tail = stream_option("--tail", "-t", help="Stream it.")
    app = typer.Typer()

    @app.command("new")
    @streams(tail, StopResult)
    def new(follow: bool = tail) -> None:
        pass

    @app.command("old")
    def old() -> None:
        pass

    root = typer.main.get_command(app)
    assert core_schema.build(root).streams["new"].option == "--tail"
    assert root.commands["new"].params[0].opts == ["--tail", "-t"]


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


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
def test_every_declared_result_is_checked_against_real_output(
    fake, tmp_path, monkeypatch, json_output_matches_the_schema
):
    # Run every command that has a schema entry once with --json, so a wrong @results on
    # any of them fails here, not only on the commands other tests happen to run with it.
    # attach, the one command that only hands the terminal over, has a null entry. The
    # options that hand it over instead of printing (logs -f, start --foreground,
    # harness run --no-tmux) are not run. A command that can stream is run with its
    # streaming option too, so each line it prints is checked against its stream's schema.
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    models = tmp_path / "models"
    models.mkdir()
    (models / "extra.gguf").write_text("not a real model")

    def run(*argv: str) -> dict:
        # harness run and add pass on what follows the name, so their --json is given first.
        out = runner.invoke(cli.app, list(argv) if "--json" in argv else [*argv, "--json"])
        assert out.exit_code == 0, (argv, out.output)
        return json.loads(out.stdout)

    def stream(*argv: str) -> list[dict]:
        out = runner.invoke(cli.app, list(argv))
        assert out.exit_code == 0, (argv, out.output)
        return [json.loads(line) for line in out.stdout.splitlines()]

    run("start", "good", "--dry-run")
    single = config_path().read_text()
    config_path().write_text('mode = "router"\n' + single)
    run("start", "--dry-run")
    config_path().write_text(single)
    run("start", "good", "--timeout", "20")
    run("status")
    run("logs")
    run("restart", "--timeout", "20")
    run("bench", "run", "good")
    run("bench", "history")
    run("bench", "tools")
    run("harness", "env")
    run("harness", "list")
    run("harness", "run", "-d", "--json", "sleep", "60")
    run("harness", "stop", "sleep")
    run("harness", "ask", "agent", "do it")
    job = run("harness", "ask", "agent", "SLOW task", "-d")["job"]
    run("harness", "result", job)
    streamed = stream("harness", "ask", "agent", "do it", "--stream")
    stream("harness", "result", streamed[-1]["result"]["job"], "--follow")
    run("harness", "cancel", job)
    run("harness", "jobs")
    run("harness", "jobs", "prune")
    run("harness", "add", "--json", "mine", "sh")
    run("harness", "remove", "mine")
    run("harness", "prune")
    run("model", "scan", str(models))
    run("model", "add", str(models / "extra.gguf"), "--name", "extra")
    run("model", "list")
    run("model", "remove", "extra")
    run("model", "prune")
    run("schema")
    run("stop")

    root = typer.main.get_command(cli.app)
    declared = {
        (path, model.__name__)
        for path, command in core_schema.commands(root)
        for model in core_schema.declared(command) or ()
    } | {
        (path, model.__name__)
        for path, command in core_schema.commands(root)
        for model in (core_schema.streamed(command) or ("", ()))[1]
    }
    assert set(json_output_matches_the_schema) == declared
