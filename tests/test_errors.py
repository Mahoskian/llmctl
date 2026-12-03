"""Error codes: every failure names a stable code, and the code decides the exit code."""

from __future__ import annotations

import ast
import copy
import os
import pickle
import re
import shutil
from pathlib import Path
from urllib.parse import urlparse

import pytest

from llmctl import cli
from llmctl.commands import harness, model, restart, start
from llmctl.core import bench, config, harnesses, jobs, server
from llmctl.core.errors import ErrorCode, ExitCode
from llmctl.core.models import LlmctlError
from llmctl.core.tmux import SessionExists, TmuxError, TmuxSession
from llmctl.ui import console

PACKAGE = Path(__file__).parent.parent / "llmctl"
needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")


def test_every_raise_names_a_code():
    # Static, so a raise on a path no test reaches cannot slip through without one.
    missing = []
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "LlmctlError"
                and not any(keyword.arg == "code" for keyword in node.keywords)
            ):
                missing.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    assert missing == []


def test_codes_are_unique_and_each_has_an_error_class():
    assert len(ErrorCode.__members__) == len(ErrorCode)  # no two names share a string
    for code in ErrorCode:
        assert re.fullmatch(r"[a-z]+(_[a-z]+)*", code.value), code
    assert {code.exit_code for code in ErrorCode} == set(ExitCode)
    # Usage means it never ran, so only these two share typer's exit code.
    usage = {code for code in ErrorCode if code.exit_code == ExitCode.USAGE}
    assert usage == {ErrorCode.INVALID_ARGUMENT, ErrorCode.UNSUPPORTED}


def test_each_exit_code_keeps_its_number_and_says_what_it_means():
    assert [int(code) for code in ExitCode] == [1, 2, 3, 4, 5]
    assert ExitCode(3) is ExitCode.NOT_FOUND  # looked up by number, as before
    for code in ExitCode:
        assert code.meaning and "\n" not in code.meaning, code


# Each code's class, written out again so moving a code to another class fails a test.
EXPECTED_CLASS = {
    "start_failed": 1,
    "request_failed": 1,
    "invalid_argument": 2,
    "unsupported": 2,
    "model_not_found": 3,
    "harness_not_found": 3,
    "job_not_found": 3,
    "file_not_found": 3,
    "already_running": 4,
    "not_running": 4,
    "still_loading": 4,
    "model_running": 4,
    "port_in_use": 4,
    "already_exists": 4,
    "no_conversation": 4,
    "server_not_found": 5,
    "command_not_found": 5,
    "tmux_failed": 5,
    "bad_config": 5,
}


def test_each_code_is_in_its_class():
    assert {code.value: int(code.exit_code) for code in ErrorCode} == EXPECTED_CLASS


def test_the_error_survives_pickle_and_copy():
    # A program calling llmctl from a process pool gets the error back through pickle.
    error = LlmctlError("no", code=ErrorCode.JOB_NOT_FOUND, hint="look elsewhere")
    for again in (pickle.loads(pickle.dumps(error)), copy.copy(error), copy.deepcopy(error)):
        assert type(again) is LlmctlError
        assert (str(again), again.code, again.hint) == ("no", "job_not_found", "look elsewhere")


def test_the_code_is_part_of_the_error():
    error = LlmctlError("no", code=ErrorCode.JOB_NOT_FOUND, hint="look elsewhere")
    assert (str(error), error.code, error.hint) == ("no", "job_not_found", "look elsewhere")
    assert LlmctlError("no", code=ErrorCode.START_FAILED).hint is None


def _code(call) -> str:
    with pytest.raises(LlmctlError) as info:
        call()
    return info.value.code


def test_failures_carry_the_code_of_their_kind():
    assert _code(lambda: harnesses.add("bad name!", ["x"])) == "invalid_argument"
    assert _code(lambda: start.plan("nope")) == "model_not_found"
    assert _code(lambda: harnesses.remove("nope")) == "harness_not_found"
    assert _code(lambda: jobs.result("nope")) == "job_not_found"
    assert _code(lambda: restart.run()) == "not_running"
    harnesses.add("mine", ["x"])
    assert _code(lambda: harnesses.add("mine", ["x"])) == "already_exists"


@pytest.mark.parametrize("text", ["port = ", 'port = "not a number"'])
def test_a_bad_config_file_is_a_coded_error(text):
    with pytest.raises(LlmctlError, match="bad config file") as info:
        config.parse(text)
    assert info.value.code == "bad_config"


CLASSES = [
    # (command line, code, exit code): one or more per class of failure
    (["harness", "add", "bad name!", "x"], "invalid_argument", 2),
    (["harness", "remove", "qwen"], "unsupported", 2),
    (["start", "nope", "--dry-run"], "model_not_found", 3),
    (["harness", "result", "nope"], "job_not_found", 3),
    (["restart"], "not_running", 4),
    (["start", "qwen", "--foreground"], "server_not_found", 5),
    (["model", "list"], "bad_config", 5),
]


@pytest.mark.parametrize(("argv", "code", "exit_code"), CLASSES)
def test_each_class_of_failure_has_its_exit_code(
    argv, code, exit_code, monkeypatch, capsys, tmp_path
):
    # Nothing is at this path, so --foreground stops before it could exec a server.
    monkeypatch.setenv("LLMCTL_SERVER", str(tmp_path / "no-such-llama-server"))
    if code == "bad_config":
        config.config_path().write_text("port = ")
    _assert_fails(argv, code, exit_code, monkeypatch, capsys)


@needs_tmux
def test_an_operation_that_ran_and_failed_exits_1(fake, monkeypatch, capsys):
    # The stand-in server crashes on start for this model.
    _assert_fails(["bench", "run", "broken", "--no-tools"], "start_failed", 1, monkeypatch, capsys)


def _assert_fails(argv, code, exit_code, monkeypatch, capsys):
    """Run `llmctl argv` as the installed command does; check the code and exit code."""
    seen = []

    def spy(error, as_json=False):
        seen.append(error)
        console.fail(error, as_json=as_json)

    monkeypatch.setattr(cli, "fail", spy)
    monkeypatch.setattr("sys.argv", ["llmctl", *argv])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert [error.code for error in seen] == [code]
    assert exit_info.value.code == exit_code
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "Traceback" not in err


def test_scan_tells_a_missing_directory_from_a_file(tmp_path):
    file = tmp_path / "model.gguf"
    file.write_text("x")
    assert _code(lambda: model.scan(file)) == "invalid_argument"
    assert _code(lambda: model.scan(tmp_path / "nowhere")) == "file_not_found"


def test_a_config_that_is_not_utf8_is_a_bad_config(monkeypatch, capsys):
    config.config_path().write_bytes(b"port = 8080\n# \xff\n")
    _assert_fails(["model", "list"], "bad_config", 5, monkeypatch, capsys)
    assert _code(harnesses.defined_in_file) == "bad_config"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_an_unreadable_config_is_a_bad_config(monkeypatch, capsys):
    config.config_path().chmod(0)
    _assert_fails(["model", "list"], "bad_config", 5, monkeypatch, capsys)


def test_a_corrupt_bench_history_line_is_skipped_not_a_bad_config(monkeypatch, capsys):
    kept = bench.new_result("good", "/m.gguf", 4096)
    bench.save(kept)
    path = bench.history_path()
    # Bad lines before the good one too, so a reader that stops at the first loses it.
    path.write_bytes(b'{"model": 5}\n\xff\xfe\n' + path.read_bytes() + b"not json\n")
    assert bench.history().results == [kept]
    monkeypatch.setattr("sys.argv", ["llmctl", "bench", "history"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0
    assert capsys.readouterr().err == ""


def test_harness_prune_on_a_first_run_creates_the_config(monkeypatch, capsys):
    config.config_path().unlink()
    monkeypatch.setattr("sys.argv", ["llmctl", "harness", "prune"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0
    assert capsys.readouterr().err == ""
    assert config.config_path().exists()


@pytest.mark.parametrize(
    "props",
    [
        {"model_path": 5, "default_generation_settings": {"n_ctx": "lots"}},
        {"default_generation_settings": "lots"},
        ["not", "an", "object"],
    ],
)
def test_a_server_with_odd_props_is_up_with_no_details(props, monkeypatch, capsys):
    # Something else on the port that says it is healthy but answers /props its own way.
    answers = {"/health": {"status": "ok"}, "/props": props}
    monkeypatch.setattr(server, "_get", lambda url, timeout=2.0: answers[urlparse(url).path])
    assert server.probe("http://127.0.0.1:1") == server.Probe()
    monkeypatch.setattr("sys.argv", ["llmctl", "status"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0
    assert capsys.readouterr().err == ""


@needs_tmux
def test_a_start_that_loses_the_race_reports_already_running(fake, monkeypatch, capsys):
    real_create = TmuxSession.create

    def racing(self, command):
        real_create(self, ["sleep", "60"])  # another start creates the session first
        real_create(self, command)

    monkeypatch.setattr(TmuxSession, "create", racing)
    _assert_fails(["start", "good", "--no-wait"], "already_running", 4, monkeypatch, capsys)


@needs_tmux
def test_a_harness_run_that_loses_the_race_reports_already_running(fake, tmp_path, monkeypatch):
    start.run("good", timeout=20)
    monkeypatch.chdir(tmp_path)
    real_create = TmuxSession.create_interactive

    def racing(self, command, **kwargs):
        real_create(self, ["sleep", "60"], **kwargs)  # another run opens it first
        real_create(self, command, **kwargs)

    monkeypatch.setattr(TmuxSession, "create_interactive", racing)
    assert _code(lambda: harness.run(["sleep", "30"], attach=False)) == "already_running"


@needs_tmux
@pytest.mark.parametrize("interactive", [False, True])
def test_tmux_tells_a_session_another_start_made_and_leaves_it(
    fake, tmp_path, monkeypatch, interactive
):
    # The race itself: the session appears after the check and before new-session.
    session = TmuxSession(name=config.load().session)
    session.create(["sleep", "60"])
    real_exists = TmuxSession.exists
    answers = [False]  # the check before new-session misses it
    monkeypatch.setattr(
        TmuxSession, "exists", lambda self: answers.pop() if answers else real_exists(self)
    )
    with pytest.raises(SessionExists):
        if interactive:
            session.create_interactive(["sleep", "30"], cwd=str(tmp_path), env={})
        else:
            session.create(["sleep", "30"])
    assert real_exists(session)  # the winner's session is not killed


@needs_tmux
def test_a_tmux_failure_that_is_not_a_race_is_tmux_failed(fake, monkeypatch, capsys):
    def broken(self, command):
        raise TmuxError("server exited unexpectedly")

    monkeypatch.setattr(TmuxSession, "create", broken)
    _assert_fails(["start", "good", "--no-wait"], "tmux_failed", 5, monkeypatch, capsys)


@needs_tmux
def test_a_server_already_running_exits_4(fake, monkeypatch, capsys):
    start.run("good", wait=False)
    _assert_fails(["start", "good", "--no-wait"], "already_running", 4, monkeypatch, capsys)


@needs_tmux
def test_a_missing_harness_program_is_an_environment_error(fake, monkeypatch, capsys):
    start.run("good", timeout=20)
    argv = ["harness", "run", "--no-tmux", "--", "no-such-program-xyz"]
    _assert_fails(argv, "command_not_found", 5, monkeypatch, capsys)


@needs_tmux
def test_resuming_a_job_with_no_conversation_is_a_state_error(fake, tmp_path, monkeypatch):
    start.run("good", timeout=20)
    folder = jobs.jobs_dir() / "abc123"
    folder.mkdir(parents=True)
    job = jobs.Job(
        id="abc123",
        harness="agent",
        prompt="hi",
        cwd=str(tmp_path),
        command=["x"],
        started_at="2026-12-03T00:00:00Z",
    )
    (folder / "job.json").write_text(job.model_dump_json())
    assert _code(lambda: harness.ask("agent", "again", resume="abc123")) == "no_conversation"


def test_the_error_line_shows_the_hint_as_written(capsys):
    error = LlmctlError("no [models.x] block", code=ErrorCode.BAD_CONFIG, hint="fix [it]")
    with pytest.raises(SystemExit) as exit_info:
        console.fail(error)
    assert exit_info.value.code == 5
    assert capsys.readouterr().err == "error: no [models.x] block; fix [it]\n"


def test_what_to_do_next_is_the_hint_not_the_message(monkeypatch, capsys):
    with pytest.raises(LlmctlError) as info:
        jobs.result("nope")
    assert (info.value.message, info.value.hint) == (
        "unknown job 'nope'",
        "see 'llmctl harness jobs'",
    )
    harnesses.add("mine", ["x"])
    monkeypatch.setattr("sys.argv", ["llmctl", "harness", "add", "mine", "x"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 4
    err = capsys.readouterr().err
    assert err == "error: a harness named 'mine' is already in the config; remove it first\n"


def test_the_error_line_shows_emoji_codes_as_written(capsys):
    with pytest.raises(SystemExit):
        console.fail(LlmctlError("unknown job ':fire:x:smile:'", code=ErrorCode.JOB_NOT_FOUND))
    assert capsys.readouterr().err == "error: unknown job ':fire:x:smile:'\n"
