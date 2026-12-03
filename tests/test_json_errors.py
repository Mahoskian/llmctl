"""Under --json a failure is a JSON document on stdout, not a line of text."""

from __future__ import annotations

import ast
import json
import shutil
import sys
from pathlib import Path

import pytest

from llmctl import cli
from llmctl.core import config
from llmctl.core.errors import ErrorCode, LlmctlError
from llmctl.core.models import ErrorDocument, StartResult
from llmctl.ui import console

PACKAGE = Path(__file__).parent.parent / "llmctl"
needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")


def test_every_command_takes_the_shared_json_option():
    # Static, so a new command that defines its own --json cannot slip through.
    own = []
    for path in PACKAGE.rglob("*.py"):
        if path == PACKAGE / "ui" / "console.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and node.value == "--json":
                own.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    assert own == []


def _run(argv, monkeypatch, capsys) -> tuple[int, str, str]:
    """Run `llmctl argv` as the installed command does: exit code, stdout, stderr."""
    monkeypatch.setattr("sys.argv", ["llmctl", *argv])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    out = capsys.readouterr()
    return exit_info.value.code, out.out, out.err


def _error(stdout: str) -> dict:
    """The error document stdout holds, checked to be that and nothing else."""
    document = json.loads(stdout)  # fails on anything but one JSON document
    assert list(document) == ["error"]
    assert list(document["error"]) == ["code", "message", "hint"]
    return document["error"]


CLASSES = [
    # (command line, code, exit code): one or more per class of failure
    (["harness", "add", "--json", "bad name!", "x"], "invalid_argument", 2),
    (["harness", "remove", "qwen", "--json"], "unsupported", 2),
    (["start", "nope", "--dry-run", "--json"], "model_not_found", 3),
    (["harness", "result", "nope", "--json"], "job_not_found", 3),
    (["restart", "--json"], "not_running", 4),
    (["start", "qwen", "--foreground", "--json"], "server_not_found", 5),
]


@pytest.mark.parametrize(("argv", "code", "exit_code"), CLASSES)
def test_a_failure_under_json_is_an_error_document(
    argv, code, exit_code, monkeypatch, capsys, tmp_path
):
    # Nothing is at this path, so --foreground stops before it could exec a server.
    monkeypatch.setenv("LLMCTL_SERVER", str(tmp_path / "no-such-llama-server"))
    status, stdout, stderr = _run(argv, monkeypatch, capsys)
    assert status == exit_code
    error = _error(stdout)
    assert error["code"] == code
    assert error["message"] and "\n" not in error["message"]
    # The line for a person is still on stderr, as without --json.
    assert stderr.startswith("error: ")


def test_the_document_holds_the_message_and_hint_apart(monkeypatch, capsys):
    status, stdout, stderr = _run(["harness", "result", "nope", "--json"], monkeypatch, capsys)
    assert ErrorDocument.model_validate_json(stdout).error.code == ErrorCode.JOB_NOT_FOUND
    assert _error(stdout) == {
        "code": "job_not_found",
        "message": "unknown job 'nope'",
        "hint": "see 'llmctl harness jobs'",
    }
    assert stderr == "error: unknown job 'nope'; see 'llmctl harness jobs'\n"


def test_an_error_with_no_hint_has_a_null_hint(monkeypatch, capsys):
    _, stdout, _ = _run(["start", "nope", "--dry-run", "--json"], monkeypatch, capsys)
    assert _error(stdout)["hint"] is None


@pytest.mark.parametrize("text", [b"port = ", b"port = 8080\n# \xff\n"])
def test_a_bad_config_file_under_json_is_an_error_document(text, monkeypatch, capsys):
    config.config_path().write_bytes(text)
    status, stdout, _ = _run(["model", "list", "--json"], monkeypatch, capsys)
    assert status == 5
    assert _error(stdout)["code"] == "bad_config"


def test_markup_and_emoji_in_a_message_reach_the_document_as_written(monkeypatch, capsys):
    _, stdout, _ = _run(["harness", "result", "[b]:fire:", "--json"], monkeypatch, capsys)
    assert _error(stdout)["message"] == "unknown job '[b]:fire:'"


@pytest.mark.parametrize(
    ("argv", "code", "written"),
    [
        # Python hands a byte that is not UTF-8 in argv over as a lone surrogate.
        (["harness", "result", "\udcff", "--json"], "job_not_found", "unknown job '\\xff'"),
        (["model", "add", "/no\udcffpe.gguf", "--json"], "file_not_found", "/no\\xffpe.gguf"),
    ],
)
def test_a_message_holding_a_non_utf8_argument_is_still_an_error_document(
    argv, code, written, monkeypatch, capsys
):
    # As Python's own stderr does; the captured one would refuse the surrogate.
    sys.stderr.reconfigure(errors="backslashreplace")
    status, stdout, stderr = _run(argv, monkeypatch, capsys)
    assert status == 3
    error = _error(stdout)
    assert error["code"] == code
    assert written in error["message"]
    assert stderr.startswith("error: ")


def test_without_json_the_failure_is_one_line_on_stderr_only(monkeypatch, capsys):
    status, stdout, stderr = _run(["harness", "result", "nope"], monkeypatch, capsys)
    assert (status, stdout) == (3, "")
    assert stderr == "error: unknown job 'nope'; see 'llmctl harness jobs'\n"


def test_json_asked_for_by_one_run_does_not_carry_into_the_next(monkeypatch, capsys):
    _run(["harness", "result", "nope", "--json"], monkeypatch, capsys)
    status, stdout, _ = _run(["harness", "result", "nope"], monkeypatch, capsys)
    assert (status, stdout) == (3, "")


def test_a_failure_before_the_options_are_parsed_does_not_use_an_earlier_runs_json(
    monkeypatch, capsys
):
    def fails_before_parsing():
        raise LlmctlError("too early", code=ErrorCode.INVALID_ARGUMENT)

    monkeypatch.setattr(console, "json_requested", True)  # as an earlier --json run left it
    monkeypatch.setattr(cli, "app", fails_before_parsing)
    status, stdout, _ = _run([], monkeypatch, capsys)
    assert (status, stdout) == (2, "")


def test_a_json_flag_meant_for_the_harness_is_not_llmctls(monkeypatch, capsys):
    # Everything after the command belongs to it, so this --json is the program's own.
    argv = ["harness", "run", "--no-tmux", "--", "some-agent", "--json"]
    status, stdout, stderr = _run(argv, monkeypatch, capsys)
    assert (status, stdout) == (4, "")
    assert stderr.startswith("error: no server is running")


@needs_tmux
def test_an_operation_that_ran_and_failed_under_json_is_an_error_document(
    fake, monkeypatch, capsys
):
    # The stand-in server crashes on start for this model.
    argv = ["bench", "run", "broken", "--no-tools", "--json"]
    status, stdout, _ = _run(argv, monkeypatch, capsys)
    assert status == 1
    assert _error(stdout)["code"] == "start_failed"


@needs_tmux
def test_a_failed_result_under_json_is_the_result_not_an_error(fake, monkeypatch, capsys):
    # A command whose result says it failed prints that result, the one document on stdout;
    # its state and log tail say what went wrong, so there is no error document as well.
    status, stdout, _ = _run(["start", "broken", "--json"], monkeypatch, capsys)
    assert status == 1
    assert StartResult.model_validate_json(stdout).state == "failed"
