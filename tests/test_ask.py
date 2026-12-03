"""Handing a harness one task, headless: ask, result, jobs, cancel."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llmctl import cli
from llmctl.cli import app
from llmctl.commands import harness, start, status
from llmctl.core import config, jobs
from llmctl.core.errors import ErrorCode
from llmctl.core.models import AskResult, HarnessEnv, LlmctlError
from llmctl.core.tmux import WINDOW, TmuxServer, TmuxSession
from llmctl.ui import views

pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
runner = CliRunner()


def _job_folder(
    job_id: str,
    *,
    days_ago: float = 0,
    exit_code: int | None = None,
    tmux_session=None,
    tmux_server=None,
    boot=None,
    url=None,
    harness="agent",
) -> Path:
    """A job's folder as a run leaves it, for a job started `days_ago` days back."""
    folder = jobs.jobs_dir() / job_id
    folder.mkdir(parents=True)
    job = jobs.Job(
        id=job_id,
        harness=harness,
        prompt="hi",
        cwd=str(folder),
        command=["x"],
        url=url,
        started_at=datetime.now(UTC) - timedelta(days=days_ago),
        detached=tmux_session is not None,
        tmux_session=tmux_session,
        tmux_server=tmux_server,
        boot=boot,
    )
    (folder / "job.json").write_text(job.model_dump_json())
    (folder / "out.jsonl").write_text(json.dumps({"type": "result", "result": "an answer"}) + "\n")
    if exit_code is not None:
        (folder / "exit").write_text(f"{exit_code}\n")
    return folder


@pytest.fixture
def served(fake, tmp_path, monkeypatch):
    """A running (stand-in) server, with the test in a project directory."""
    start.run("good", timeout=20)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    return project


def test_ask_runs_the_task_and_returns_its_answer(served, fake):
    result = harness.ask("agent", "write the tests")
    assert isinstance(result, AskResult)
    assert (result.state, result.ok, result.exit_code) == ("done", True, 0)
    prompt, kind, approval, worktree, url, cwd = result.answer.split("|")
    assert (prompt, kind, worktree) == ("write the tests", "new", "")
    assert approval == "auto-edit"  # the default: edits allowed, shell commands not
    assert url == f"http://127.0.0.1:{fake}/v1"
    assert cwd == str(served)
    assert (result.turns, result.seconds) == (2, 1.5)
    assert (result.input_tokens, result.output_tokens) == (9000, 40)
    assert result.session_id and result.output_path.exists()
    assert harness.result(result.job) == result  # readable again later
    assert jobs.load(result.job).url == url  # the server it went to, kept with the job


def test_resume_by_job_id_continues_the_conversation_where_it_ran(served, tmp_path, monkeypatch):
    first = harness.ask("agent", "start")
    monkeypatch.chdir(tmp_path)  # resuming from somewhere else
    second = harness.ask("agent", "follow up", resume=first.job)
    prompt, kind, *_, cwd = second.answer.split("|")
    assert (prompt, kind) == ("follow up", "resumed")
    assert second.session_id == first.session_id
    assert cwd == str(served)  # it went back to the first job's directory

    by_session = harness.ask("agent", "again", resume=first.session_id)
    assert by_session.session_id == first.session_id
    assert by_session.cwd == str(tmp_path)  # a bare session id runs where you are


def test_approval_and_worktree_are_passed_through(served):
    result = harness.ask("agent", "plan it", approval="plan", worktree="feature-x")
    _, _, approval, worktree, *_ = result.answer.split("|")
    assert (approval, worktree) == ("plan", "feature-x")
    assert (result.approval, result.worktree) == ("plan", "feature-x")
    with pytest.raises(LlmctlError, match="no approval mode 'everything'"):
        harness.ask("agent", "x", approval="everything")


def test_a_failed_task_says_why(served):
    crashed = harness.ask("agent", "CRASH please")
    assert (crashed.state, crashed.ok, crashed.exit_code) == ("failed", False, 3)
    assert "model server went away" in crashed.detail

    errored = harness.ask("agent", "ERROR in the harness")
    assert (errored.state, errored.ok) == ("failed", False)

    denied = harness.ask("agent", "DENY this")
    assert denied.ok and denied.denials == ["run_shell_command"]


def test_ask_refuses_what_it_cannot_do(served, fake):
    with pytest.raises(LlmctlError, match="unknown harness"):
        harness.ask("nope", "x")
    with pytest.raises(LlmctlError, match="no headless mode"):
        harness.ask("chatonly", "x")
    with pytest.raises(LlmctlError, match="prompt is empty"):
        harness.ask("agent", "  ")
    with pytest.raises(LlmctlError, match="unknown job"):
        harness.result("zzzzzz")
    assert harness.job_list().jobs == []  # nothing above got as far as running


def test_ask_needs_a_running_server(fake):
    with pytest.raises(LlmctlError, match="no server is running"):
        harness.ask("agent", "x")


def test_detached_task_runs_in_tmux_and_can_be_read_later(served):
    started = harness.ask("agent", "write the docs", detach=True)
    assert started.job
    finished = harness.result(started.job, wait=True, timeout=20)
    assert (finished.state, finished.ok) == ("done", True)
    assert finished.answer.startswith("write the docs|new|auto-edit")
    assert finished.cwd == str(served)


def test_detached_task_reports_progress_and_can_be_cancelled(served):
    started = harness.ask("agent", "SLOW task", detach=True)
    for _ in range(50):
        current = harness.result(started.job)
        if current.detail and "thinking" in current.detail:
            break
        time.sleep(0.1)
    assert current.state == "running"
    assert current.tmux_session and "thinking" in current.detail

    cancelled = harness.cancel(started.job)
    assert cancelled.state == "lost"  # killed before it could report an exit code
    assert status.run().state == "running"  # the model server is untouched


def test_ask_warns_while_another_task_is_running_on_the_server(served):
    first = harness.ask("agent", "SLOW task", detach=True)
    try:
        assert first.warnings == []  # a lone task
        second = harness.ask("agent", "write the docs")
        assert second.state == "done"
        [warning] = second.warnings
        assert warning.startswith(f"job {first.job} (agent) is still running on this server")
        assert "share a slot" in warning and "re-evaluates the prompt" in warning
        assert harness.result(second.job).warnings == []  # said as it started, not kept

        third = harness.ask("agent", "SLOW too", detach=True)
        try:
            assert third.warnings == second.warnings  # the second has ended: not named
            fourth = harness.ask("agent", "write more docs")
            [warning] = fourth.warnings
            named = ", ".join(f"{j} (agent)" for j in sorted([first.job, third.job]))
            assert warning.startswith(f"jobs {named} are still running")
        finally:
            harness.cancel(third.job)
    finally:
        harness.cancel(first.job)
    assert harness.ask("agent", "alone again").warnings == []  # cancelled ones are over


def _hold(folder: Path):
    """The lock a foreground run holds while it runs; closing it ends the run."""
    lock = open(folder / "lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    return lock


def test_ask_names_only_running_tasks_known_to_be_on_its_server(served, fake):
    url = f"http://127.0.0.1:{fake}/v1"
    with contextlib.ExitStack() as held:
        held.enter_context(_hold(_job_folder("othsrv", url="http://127.0.0.1:1/v1")))
        held.enter_context(_hold(_job_folder("oldjob")))  # from before jobs kept their server
        _job_folder("ended0", url=url, exit_code=0)
        assert harness.ask("agent", "go").warnings == []

        # Its harness name is rich markup: the human view must print it as written.
        held.enter_context(_hold(_job_folder("same00", url=url, harness="[red]agent[/]")))
        out = runner.invoke(app, ["harness", "ask", "agent", "go", "--json"])
        assert out.exit_code == 0, out.output
        [warning] = json.loads(out.stdout)["warnings"]
        assert warning.startswith("job same00 ([red]agent[/]) is still running")

        out = runner.invoke(app, ["harness", "ask", "agent", "go"])
        assert out.exit_code == 0, out.output
        assert f"warning: {warning}" in out.stdout  # one line, whatever the terminal width


def test_ask_is_not_stopped_by_a_running_task_it_cannot_read(served, fake):
    url = f"http://127.0.0.1:{fake}/v1"
    folder = _job_folder("weird0", url=url)
    odd = {"type": "assistant", "message": "not an object"}  # its reader raises on this
    (folder / "out.jsonl").write_text(json.dumps(odd) + "\n")
    with _hold(folder):
        outcome = harness.ask("agent", "go")
    assert outcome.state == "done" and outcome.warnings == []


def test_foreground_task_in_flight_is_running_not_lost(tmp_path, capsys):
    # A foreground task has no tmux session; while it runs it must not look killed.
    go = tmp_path / "go"
    job = jobs.Job(
        id="fg0001",
        harness="agent",
        prompt="wait",
        cwd=str(tmp_path),
        command=["sh", "-c", 'while [ ! -e "$0" ]; do sleep 0.05; done; echo finished', str(go)],
        started_at=datetime.now(UTC),
    )
    settings = HarnessEnv(url="http://127.0.0.1:1/v1", model="m", variables={})
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(jobs.run, job, settings)
        try:
            while not (jobs.jobs_dir() / job.id / "job.json").exists():
                time.sleep(0.02)
            current = jobs.result(job.id)
            listed = jobs.listing().jobs
        finally:
            go.touch()  # always let the task end, or the pool would wait on it forever
        finished = running.result(timeout=10)
    assert (current.state, current.tmux_session) == ("running", None)
    assert [j.state for j in listed] == ["running"]
    assert (finished.state, finished.answer) == ("done", "finished")
    views.show_ask(current)
    shown = capsys.readouterr().out
    assert "running" in shown and "tmux attach" not in shown  # there is no session to watch


RUN_IN_ANOTHER_LLMCTL = """
import sys
from datetime import UTC, datetime
from llmctl.core import jobs
from llmctl.core.models import HarnessEnv

job = jobs.Job(id="killed", harness="agent", prompt="wait", cwd=sys.argv[1],
               command=sys.argv[2:], started_at=datetime.now(UTC))
jobs.run(job, HarnessEnv(url="http://127.0.0.1:1/v1", model="m", variables={}))
"""


def _wait_until(condition, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_a_foreground_task_outlives_the_llmctl_that_started_it(tmp_path):
    go, started = tmp_path / "go", tmp_path / "started"
    wait = [
        "sh",
        "-c",
        ': >"$1"; while [ ! -e "$0" ]; do sleep 0.05; done; echo finished',
        str(go),
        str(started),
    ]
    llmctl = subprocess.Popen([sys.executable, "-c", RUN_IN_ANOTHER_LLMCTL, str(tmp_path), *wait])
    try:
        # Its harness running, not only its job.json saved: killed before it starts the
        # harness, llmctl leaves a job that is truly lost.
        _wait_until(started.exists)
        llmctl.kill()  # SIGKILL: no chance to clean up, and no core dump
        llmctl.wait()
        assert jobs.result("killed").state == "running"  # the harness still runs
    finally:
        go.touch()
    _wait_until(lambda: jobs.result("killed").state != "running")
    assert (jobs.result("killed").state, jobs.result("killed").answer) == ("done", "finished")
    assert (jobs.jobs_dir() / "killed" / "summary.json").exists()


def test_a_foreground_task_saved_but_not_yet_started_reads_running(tmp_path, monkeypatch):
    # Its lock is taken before its job.json is saved, so no reader finds it lost then.
    job = jobs.Job(
        id="starting",
        harness="agent",
        prompt="wait",
        cwd=str(tmp_path),
        command=["true"],
        started_at=datetime.now(UTC) - timedelta(days=1),
    )
    seen = []
    real_save = jobs._save

    def save_then_read(saved):
        real_save(saved)
        seen.append((jobs.result("starting").state, jobs.prune(timedelta(0)).removed))

    monkeypatch.setattr(jobs, "_save", save_then_read)
    settings = HarnessEnv(url="http://127.0.0.1:1/v1", model="m", variables={})
    assert jobs.run(job, settings).state == "failed"  # `true` gives no answer
    assert seen == [("running", [])]


def test_a_process_the_harness_leaves_behind_does_not_keep_the_task_running(tmp_path):
    # Like an agent that starts a dev server: its output goes elsewhere, and it outlives the task.
    pid_file = tmp_path / "pid"
    leave = ["sh", "-c", 'sleep 30 >/dev/null 2>&1 & echo $! >"$0"; echo started', str(pid_file)]
    job = jobs.Job(
        id="leaves",
        harness="agent",
        prompt="serve",
        cwd=str(tmp_path),
        command=leave,
        started_at=datetime.now(UTC),
    )
    settings = HarnessEnv(url="http://127.0.0.1:1/v1", model="m", variables={})
    try:
        finished = jobs.run(job, settings)
    finally:
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(pid_file.read_text()), signal.SIGTERM)
    assert (finished.state, finished.answer) == ("done", "started")
    assert (jobs.jobs_dir() / job.id / "summary.json").exists()


def test_a_finished_task_is_summarised_and_its_output_not_read_again(served, monkeypatch):
    done = harness.ask("agent", "write the tests")
    failed = harness.ask("agent", "CRASH please")
    for job in (done, failed):
        assert (jobs.jobs_dir() / job.job / "summary.json").exists()

    def parse_again(path):
        raise AssertionError(f"read {path} again")

    monkeypatch.setattr(jobs, "_events", parse_again)
    monkeypatch.setattr(jobs, "_tail", parse_again)
    (jobs.jobs_dir() / done.job / "out.jsonl").write_text("overwritten\n")
    assert harness.result(done.job) == done
    assert harness.result(failed.job) == failed
    assert {j.job: j for j in harness.job_list().jobs} == {done.job: done, failed.job: failed}


def test_a_task_is_not_summarised_until_all_of_it_has_ended(served):
    detached = harness.ask("agent", "SLOW task", detach=True)
    assert harness.result(detached.job).state == "running"
    assert not (jobs.jobs_dir() / detached.job / "summary.json").exists()
    harness.cancel(detached.job)
    assert harness.result(detached.job).state == "lost"
    assert not (jobs.jobs_dir() / detached.job / "summary.json").exists()

    # An exit code is there but its tmux session is still up: tee may not be done.
    session = config.load().session  # the stand-in server's session, which is up
    folder = _job_folder("exited", tmux_session=session, exit_code=0)
    assert harness.result("exited").state == "done"
    assert not (folder / "summary.json").exists()


def test_a_task_that_ends_while_it_is_read_is_not_summarised_from_half_its_output(monkeypatch):
    # The exit code is written and tee is still copying the last line when the read starts.
    folder = _job_folder("ending", exit_code=0)
    (folder / "out.jsonl").write_text(json.dumps({"type": "assistant"}) + "\n")
    lock = open(folder / "lock", "w")  # the run's wrapper and tee, still holding it
    fcntl.flock(lock, fcntl.LOCK_EX)
    read = jobs._events

    def tee_finishes_during_the_read(path):
        events = read(path)
        with open(folder / "out.jsonl", "a") as out:
            out.write(json.dumps({"type": "result", "result": "an answer"}) + "\n")
        lock.close()  # tee has ended: the run is over
        return events

    monkeypatch.setattr(jobs, "_events", tee_finishes_during_the_read)
    assert harness.result("ending").state == "running"  # no answer yet, and not over
    assert not (folder / "summary.json").exists()
    monkeypatch.setattr(jobs, "_events", read)
    assert (harness.result("ending").state, harness.result("ending").answer) == (
        "done",
        "an answer",
    )
    assert (folder / "summary.json").exists()


@pytest.mark.parametrize("detached", [True, False], ids=["tmux", "lock"])
@pytest.mark.parametrize(("exit_code", "ends_as"), [(0, "done"), (3, "failed")])
def test_a_task_whose_output_is_still_being_copied_is_running_until_it_is_over(
    monkeypatch, detached, exit_code, ends_as
):
    # The wrapper has written its exit code, but tee has not yet copied the answer and
    # its session (or lock) is still up: `result --wait` must wait for the rest.
    folder = _job_folder(
        "copying", tmux_session="copying-session" if detached else None, exit_code=exit_code
    )
    (folder / "out.jsonl").write_text(json.dumps({"type": "system", "subtype": "init"}) + "\n")
    asked = 0

    def tee_ends_at_the_third_question(*_):
        nonlocal asked
        asked += 1
        if asked == 3:
            with open(folder / "out.jsonl", "a") as out:
                out.write(json.dumps({"type": "result", "result": "an answer"}) + "\n")
        return asked < 3

    if detached:
        monkeypatch.setattr(TmuxSession, "running", tee_ends_at_the_third_question)
        monkeypatch.setattr(jobs, "_held", lambda _: False)
    else:
        monkeypatch.setattr(jobs, "_held", tee_ends_at_the_third_question)
    first = harness.result("copying")
    assert (first.state, first.exit_code, first.detail) == ("running", None, "1 events so far")
    assert first.tmux_session == ("copying-session" if detached else None)
    assert not (folder / "summary.json").exists()

    monkeypatch.setattr(harness.time, "sleep", lambda _: None)
    waited = runner.invoke(app, ["harness", "result", "copying", "--wait", "--json"])
    assert (json.loads(waited.stdout)["state"], waited.exit_code) == (ends_as, int(exit_code != 0))
    assert asked == 3
    assert (folder / "summary.json").exists()


@pytest.mark.parametrize("detached", [True, False], ids=["tmux", "lock"])
@pytest.mark.parametrize("ends_at", [1, 2, 3])
def test_a_task_that_ends_normally_while_it_is_read_is_never_read_as_lost(
    monkeypatch, detached, ends_at
):
    # The task writes its exit code, then its session (or lock) goes: in a real run
    # that can happen between any two steps of a read. Here it happens just before
    # the reader's `ends_at`-th question whether the task still runs.
    folder = _job_folder("ending", tmux_session="ending-session" if detached else None)
    asked = 0

    def still_running(*_):
        nonlocal asked
        asked += 1
        if asked == ends_at:
            (folder / "exit").write_text("0\n")
        return asked < ends_at

    if detached:
        monkeypatch.setattr(TmuxSession, "running", still_running)
        monkeypatch.setattr(jobs, "_held", lambda _: False)
    else:
        monkeypatch.setattr(jobs, "_held", still_running)
    seen = [harness.result("ending").state for _ in range(3)]
    assert "lost" not in seen
    assert seen[-1] == "done"
    assert (folder / "summary.json").exists()
    assert jobs.prune(timedelta(0)).removed == ["ending"]  # removed as done, not as lost


def test_a_new_task_never_gets_the_id_of_an_earlier_one(served, monkeypatch):
    draws = iter(["aaaaaa", "aaaaaa", "bbbbbb"])  # the second task draws the first's id first
    real = jobs.secrets.token_hex
    monkeypatch.setattr(
        jobs.secrets, "token_hex", lambda n=None: next(draws) if n == 3 else real(n)
    )
    first = harness.ask("agent", "one")
    second = harness.ask("agent", "two")
    assert (first.job, second.job) == ("aaaaaa", "bbbbbb")
    assert second.answer.startswith("two|")
    assert harness.result(first.job).answer.startswith("one|")


def test_an_unreadable_summary_is_rebuilt(served):
    first = harness.ask("agent", "one")
    summary = jobs.jobs_dir() / first.job / "summary.json"
    summary.write_text("{not json")
    assert harness.result(first.job) == first
    kept = json.loads(summary.read_text())
    assert kept["version"] == jobs.SUMMARY_VERSION
    assert AskResult.model_validate(kept["result"]) == first


def test_a_summary_kept_by_an_older_reading_is_rebuilt(served):
    first = harness.ask("agent", "one")
    summary = jobs.jobs_dir() / first.job / "summary.json"
    stale = first.model_copy(update={"answer": "read the old way"})
    old = {"version": jobs.SUMMARY_VERSION - 1, "result": stale.model_dump(mode="json")}
    summary.write_text(json.dumps(old))
    assert harness.result(first.job) == first
    assert json.loads(summary.read_text())["version"] == jobs.SUMMARY_VERSION


def test_a_plain_text_summary_kept_before_text_answers_is_rebuilt(served):
    # Version 1 read plain text stripped and with its line ends folded to \n.
    _add_harness("plain", "printf '  indented\\r\\nnext\\n'", None)
    first = harness.ask("plain", "one")
    assert first.answer == "  indented\r\nnext"
    summary = jobs.jobs_dir() / first.job / "summary.json"
    stale = first.model_copy(update={"answer": "indented\nnext"})
    summary.write_text(json.dumps({"version": 1, "result": stale.model_dump(mode="json")}))
    assert harness.result(first.job) == first


def test_a_summary_points_at_the_output_where_the_state_dir_is_now(served, tmp_path, monkeypatch):
    first = harness.ask("agent", "one")
    moved = tmp_path / "moved"
    shutil.move(tmp_path / "state", moved)
    monkeypatch.setenv("XDG_STATE_HOME", str(moved))
    again = harness.result(first.job)
    assert again.output_path == moved / "llmctl" / "jobs" / first.job / "out.jsonl"
    assert again.output_path.exists()
    assert again.model_copy(update={"output_path": first.output_path}) == first


def test_prune_without_tmux_keeps_detached_tasks_it_cannot_see(tmp_path, monkeypatch):
    server = TmuxServer(socket=str(tmp_path / "default"), pid=1, started=1)
    _job_folder("detrun", days_ago=40, tmux_session="llmctl-job-detrun", tmux_server=server)
    _job_folder("detdone", days_ago=40, tmux_session="llmctl-job-detdone", exit_code=0)
    _job_folder("forelost", days_ago=40)  # a foreground run holds no lock: it was killed
    monkeypatch.setenv("PATH", str(tmp_path / "no-tmux-here"))  # a cron job's PATH, say
    assert harness.job_prune().removed == ["detdone", "forelost"]
    assert [p.name for p in jobs.jobs_dir().iterdir()] == ["detrun"]


def _private_tmux(sock: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run tmux against a server of the test's own, never the default one."""
    env = {k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_TMPDIR")}
    return subprocess.run(["tmux", "-S", str(sock), *args], capture_output=True, text=True, env=env)


def _detach_old(monkeypatch, sock: Path) -> tuple[AskResult, Path, dict]:
    """A SLOW task detached on the server at `sock`, written as started 3 days ago."""
    monkeypatch.setenv("TMUX", f"{sock},1,0")  # llmctl run in a client of that server
    started = harness.ask("agent", "SLOW task", detach=True)
    job_file = jobs.jobs_dir() / started.job / "job.json"
    written = json.loads(job_file.read_text())
    written["started_at"] = (datetime.now(UTC) - timedelta(days=3)).isoformat()
    job_file.write_text(json.dumps(written))
    return started, job_file, written


def test_prune_keeps_a_detached_task_its_tmux_server_does_not_say_has_stopped(
    served, tmp_path, monkeypatch
):
    made, other, empty = served / "made.sock", tmp_path / "other.sock", tmp_path / "empty"
    empty.mkdir()
    # The job's server was started with a path relative to where llmctl runs.
    _private_tmux(Path("made.sock"), "new-session", "-d", "-s", "holder", "sleep 120")
    _private_tmux(other, "new-session", "-d", "-s", "holder", "sleep 120")
    try:
        started, job_file, written = _detach_old(monkeypatch, Path("made.sock"))
        pid, since = _private_tmux(
            made, "display-message", "-p", "#{pid} #{start_time}"
        ).stdout.split()
        assert written["tmux_server"] == {
            "socket": str(made),
            "pid": int(pid),
            "started": int(since),
        }
        assert written["boot"] == jobs._boot().model_dump()

        # Pruned later from elsewhere, by a client that finds no server or another one.
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("TMUX")
        monkeypatch.setenv("TMUX_TMPDIR", str(empty))
        assert harness.result(started.job).state == "lost"
        assert harness.job_prune(days=1).removed == []
        monkeypatch.setenv("TMUX", f"{other},1,0")
        assert harness.result(started.job).state == "lost"
        assert harness.job_prune(days=1).removed == []
        assert _private_tmux(made, "has-session", "-t", f"={started.tmux_session}").returncode == 0

        _private_tmux(made, "kill-session", "-t", f"={started.tmux_session}")
        assert harness.result(started.job).state == "lost"
        # A server that answers without the session proves nothing unless it is the job's:
        # not when none answers on the recorded socket (a private /tmp hides it, say), nor
        # when the one there has another pid or start time.
        recorded = written["tmux_server"]
        for wrong in (
            {"socket": str(tmp_path / "hidden.sock")},
            {"pid": recorded["pid"] + 1},
            {"started": recorded["started"] - 1},
        ):
            job_file.write_text(json.dumps({**written, "tmux_server": {**recorded, **wrong}}))
            assert harness.job_prune(days=1).removed == []
        # The server that made the session answers without it: the task has stopped.
        job_file.write_text(json.dumps(written))
        assert harness.job_prune(days=1).removed == [started.job]
    finally:
        for sock in (made, other):
            _private_tmux(sock, "kill-server")


def test_prune_keeps_a_detached_task_when_a_new_tmux_server_took_its_socket_path(
    served, tmp_path, monkeypatch
):
    sock = tmp_path / "s" / "default"
    sock.parent.mkdir()
    _private_tmux(sock, "new-session", "-d", "-s", "holder", "sleep 120")
    first = _private_tmux(sock, "display-message", "-p", "#{pid}").stdout.strip()
    try:
        started, _, _ = _detach_old(monkeypatch, sock)
        # The socket file is removed (rm -rf /tmp/*, say) while the job runs, and the
        # next tmux command starts a new server at the same path.
        sock.unlink()
        _private_tmux(sock, "new-session", "-d", "-s", "newcomer", "sleep 120")
        assert _private_tmux(sock, "display-message", "-p", "#{pid}").stdout.strip() != first

        monkeypatch.delenv("TMUX")
        assert harness.result(started.job).state == "lost"
        assert harness.job_prune(days=1).removed == []
        assert (jobs.jobs_dir() / started.job).exists()
    finally:
        _private_tmux(sock, "kill-server")
        with contextlib.suppress(ProcessLookupError, ValueError):
            os.kill(int(first), signal.SIGTERM)  # the job's server, now out of reach


def test_a_session_named_with_a_space_is_found_on_its_tmux_server(tmp_path):
    sock = tmp_path / "default"
    job = TmuxSession(name="my llm-job-x")  # from a config session "my llm"
    for name in ("my llm", job.name):
        _private_tmux(sock, "new-session", "-d", "-s", name, "sleep 120")
    try:
        shown = _private_tmux(sock, "display-message", "-p", "#{pid} #{start_time}").stdout
        pid, since = shown.split()
        server = TmuxServer(socket=str(sock), pid=int(pid), started=int(since))
        assert not job.missing_from(server)
        _private_tmux(sock, "kill-session", "-t", f"={job.name}")
        assert job.missing_from(server)  # and the server's session "my llm" read right
    finally:
        _private_tmux(sock, "kill-server")


FAILS_WHEN_LET = """\
import json, pathlib, sys, time
while not pathlib.Path(sys.argv[1]).exists():
    time.sleep(0.05)
print(json.dumps({"type": "system", "subtype": "init"}), flush=True)
print("model not found", file=sys.stderr)
sys.exit(3)
"""


@pytest.mark.parametrize("kept_by", ["remain-on-exit", "window", "pane"])
def test_a_failed_detached_task_is_over_once_its_program_ends_though_its_session_stays(
    served, tmp_path, monkeypatch, kept_by
):
    # A tmux.conf may keep a dead pane, and someone watching may open a window or split
    # the job's: the session then outlives the job, which must still read failed.
    sock, gate, script = tmp_path / "own.sock", tmp_path / "gate", tmp_path / "fails.py"
    script.write_text(FAILS_WHEN_LET)
    cfg = config.config_path()
    command = f'["{sys.executable}", "{script}", "{gate}"]'
    cfg.write_text(cfg.read_text() + f"\n[harnesses.fails]\ncommand = {command}\nask = []\n")
    _private_tmux(sock, "new-session", "-d", "-s", "holder", "sleep 120")
    try:
        if kept_by == "remain-on-exit":
            _private_tmux(sock, "set-option", "-g", "remain-on-exit", "on")
        monkeypatch.setenv("TMUX", f"{sock},1,0")  # llmctl run in a client of that server
        started = harness.ask("fails", "go", detach=True)
        if kept_by == "window":  # not -d: the new window becomes current, as prefix-c does
            _private_tmux(sock, "new-window", "-t", f"={started.tmux_session}:")
        elif kept_by == "pane":
            _private_tmux(sock, "split-window", "-d", "-t", f"={started.tmux_session}:{WINDOW}")
        assert harness.result(started.job).state == "running"

        gate.touch()
        _wait_until(lambda: harness.result(started.job).state != "running", timeout=5)
        ended = harness.result(started.job)
        assert (ended.state, ended.exit_code, ended.detail) == ("failed", 3, "model not found")
        assert ended.tmux_session is None
        held = _private_tmux(sock, "has-session", "-t", f"={started.tmux_session}")
        assert held.returncode == 0  # the session is still up
        assert (jobs.jobs_dir() / started.job / "summary.json").exists()
        assert [j.state for j in harness.job_list().jobs] == ["failed"]
        assert jobs.prune(timedelta(0)).removed == [started.job]  # with its session still up
    finally:
        _private_tmux(sock, "kill-server")


@pytest.mark.parametrize("printed", ["after the pane id", "instead of it"])
def test_a_detached_task_reads_running_whatever_tmux_prints_with_its_pane_id(
    served, tmp_path, monkeypatch, printed
):
    # A hook in the user's tmux.conf can print to the output new-window gives the pane id on.
    sock, gate, script = tmp_path / "own.sock", tmp_path / "gate", tmp_path / "fails.py"
    conf = tmp_path / "tmux.conf"
    conf.write_text("set-hook -g after-new-window 'display-message -p hooked'\n")
    script.write_text(FAILS_WHEN_LET)
    cfg = config.config_path()
    command = f'["{sys.executable}", "{script}", "{gate}"]'
    cfg.write_text(cfg.read_text() + f"\n[harnesses.fails]\ncommand = {command}\nask = []\n")
    _private_tmux(sock, "-f", str(conf), "new-session", "-d", "-s", "holder", "sleep 120")
    if printed == "instead of it":  # no pane id to be read: the job goes by its session
        real_run = TmuxSession._run

        def run(self, *args):
            done = real_run(self, *args)
            if args[0] == "new-window":
                done.stdout = "hooked\n"
            return done

        monkeypatch.setattr(TmuxSession, "_run", run)
    try:
        monkeypatch.setenv("TMUX", f"{sock},1,0")
        started = harness.ask("fails", "go", detach=True)
        pane = json.loads((jobs.jobs_dir() / started.job / "job.json").read_text())["tmux_pane"]
        if printed == "instead of it":
            assert pane is None
        else:
            assert pane.startswith("%") and pane[1:].isdigit()
        assert harness.result(started.job).state == "running"

        gate.touch()
        _wait_until(lambda: harness.result(started.job).state != "running", timeout=5)
        ended = harness.result(started.job)
        assert (ended.state, ended.exit_code, ended.detail) == ("failed", 3, "model not found")
    finally:
        _private_tmux(sock, "kill-server")


def test_prune_takes_a_detached_task_started_before_its_machine_last_booted_as_over(
    tmp_path, monkeypatch
):
    hidden = TmuxServer(socket=str(tmp_path / "hidden.sock"), pid=1, started=1)
    earlier = jobs.Boot(machine="here", id="earlier")
    for job_id, boot in (
        ("rebooted", earlier),
        ("thisboot", jobs.Boot(machine="here", id="now")),
        ("elsewhere", jobs.Boot(machine="there", id="earlier")),  # a shared state folder
        ("unknown", None),  # nothing recorded: started where the ids cannot be read
    ):
        _job_folder(job_id, days_ago=40, tmux_session=f"llmctl-job-{job_id}", boot=boot)
    _job_folder("noserver", days_ago=40, tmux_session="llmctl-job-noserver", boot=earlier)
    naive = _job_folder("naive", tmux_session="llmctl-job-naive", tmux_server=hidden, boot=earlier)
    written = json.loads((naive / "job.json").read_text())
    written["started_at"] = (datetime.now() - timedelta(days=40)).isoformat()  # no zone
    (naive / "job.json").write_text(json.dumps(written))
    _job_folder("newdone", days_ago=10, exit_code=0)

    monkeypatch.setattr(jobs, "_boot", lambda: None)  # not known (not Linux): no proof
    assert harness.job_prune(days=1).removed == ["newdone"]
    monkeypatch.setattr(jobs, "_boot", lambda: jobs.Boot(machine="here", id="now"))
    assert harness.job_prune(days=1).removed == ["naive", "noserver", "rebooted"]
    assert sorted(p.name for p in jobs.jobs_dir().iterdir()) == [
        "elsewhere",
        "thisboot",
        "unknown",
    ]


@pytest.mark.skipif(not Path("/proc/sys/kernel/random/boot_id").exists(), reason="Linux only")
def test_boot_is_this_machines_id_and_its_kernels_boot_id():
    assert jobs._boot() == jobs.Boot(
        machine=Path("/etc/machine-id").read_text().strip(),
        id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    )


def test_prune_keeps_a_task_whose_start_time_it_cannot_read_and_prunes_the_rest():
    for job_id, when in (("yearone", "0001-01-01T00:00:00"), ("yearmax", "9999-12-31T23:59:59")):
        job_file = _job_folder(job_id, exit_code=0) / "job.json"
        written = json.loads(job_file.read_text())
        written["started_at"] = when  # hand-written, no zone: out of range as local time
        job_file.write_text(json.dumps(written))
    _job_folder("olddone", days_ago=40, exit_code=0)
    assert harness.job_prune().removed == ["olddone"]
    assert sorted(p.name for p in jobs.jobs_dir().iterdir()) == ["yearmax", "yearone"]


def test_prune_removes_old_finished_tasks_and_keeps_running_and_recent_ones(served):
    session = config.load().session  # the stand-in server's session, which is up
    _job_folder("olddone", days_ago=40, exit_code=0)
    _job_folder("oldfail", days_ago=40, exit_code=3)
    _job_folder("oldlost", days_ago=40)  # no exit code and nothing running: killed
    _job_folder("oldtmux", days_ago=40, tmux_session=session)  # detached, still running
    foreground = _job_folder("oldfore", days_ago=40)
    _job_folder("newdone", days_ago=29, exit_code=0)
    (jobs.jobs_dir() / "stray").mkdir()  # not a job: no job.json

    with open(foreground / "lock", "w") as lock:  # a foreground run in flight holds it
        fcntl.flock(lock, fcntl.LOCK_EX)
        pruned = harness.job_prune()
        states = {j.job: j.state for j in harness.job_list().jobs}

    assert pruned.removed == ["olddone", "oldfail", "oldlost"]
    assert states == {"oldtmux": "running", "oldfore": "running", "newdone": "done"}
    assert sorted(p.name for p in jobs.jobs_dir().iterdir()) == [
        "newdone",
        "oldfore",
        "oldtmux",
        "stray",
    ]
    assert harness.job_prune(days=1).removed == ["newdone", "oldfore"]  # the run has ended
    assert harness.job_prune(days=1).removed == []
    with pytest.raises(LlmctlError, match="from 1 to 100000, not 0"):
        harness.job_prune(days=0)
    with pytest.raises(LlmctlError, match="from 1 to 100000, not 100001"):
        harness.job_prune(days=100_001)
    assert harness.job_prune(days=100_000).removed == []  # the largest still works


def test_prune_cuts_at_the_age_given():
    _job_folder("justover", days_ago=30.01, exit_code=0)
    _job_folder("justunder", days_ago=29.99, exit_code=0)
    assert harness.job_prune().removed == ["justover"]
    assert harness.job_prune(days=29).removed == ["justunder"]


def test_prune_reads_a_start_time_without_a_zone_as_local_time():
    for job_id, days_ago in (("naiveold", 40), ("naivenew", 2)):
        job_file = _job_folder(job_id, exit_code=0) / "job.json"
        written = json.loads(job_file.read_text())
        written["started_at"] = (datetime.now() - timedelta(days=days_ago)).isoformat()
        job_file.write_text(json.dumps(written))
    assert harness.job_prune().removed == ["naiveold"]


def test_cli_jobs_prune(served):
    _job_folder("olddone", days_ago=40, exit_code=0)
    _job_folder("newdone", days_ago=2, exit_code=0)

    out = runner.invoke(app, ["harness", "jobs", "-n", "1", "--json"])
    assert out.exit_code == 0, out.output
    assert [j["job"] for j in json.loads(out.stdout)["jobs"]] == ["newdone"]

    out = runner.invoke(app, ["harness", "jobs", "prune", "--json"])
    assert out.exit_code == 0, out.output
    assert json.loads(out.stdout)["removed"] == ["olddone"]

    out = runner.invoke(app, ["harness", "jobs", "prune", "--days", "1"])
    assert out.exit_code == 0 and "Removed 1 finished task started before" in out.stdout

    out = runner.invoke(app, ["harness", "jobs", "prune"])
    assert out.exit_code == 0 and "Nothing to prune" in out.stdout

    # The group's options apply to prune, or are refused; never silently dropped.
    _job_folder("olddone", days_ago=40, exit_code=0)
    out = runner.invoke(app, ["harness", "jobs", "--json", "prune"])
    assert out.exit_code == 0, out.output
    assert json.loads(out.stdout)["removed"] == ["olddone"]
    _job_folder("oldkept", days_ago=40, exit_code=0)
    out = runner.invoke(app, ["harness", "jobs", "-n", "3", "prune"])
    assert out.exit_code == 2 and "'--limit'" in out.output
    assert [p.name for p in jobs.jobs_dir().iterdir()] == ["oldkept"]  # nothing was pruned

    for days in ("0", "1000000", "99999999999"):
        out = runner.invoke(app, ["harness", "jobs", "prune", "--days", days, "--json"])
        assert out.exit_code == 2, out.output  # a usage error from typer, not a traceback
        assert "Invalid value for '--days'" in out.output


def test_a_failed_prune_under_the_jobs_json_flag_is_an_error_document(monkeypatch, capsys):
    def failing(older_than):
        raise LlmctlError("the jobs folder cannot be read", code=ErrorCode.FILE_NOT_FOUND)

    monkeypatch.setattr(jobs, "prune", failing)
    monkeypatch.setattr("sys.argv", ["llmctl", "harness", "jobs", "--json", "prune"])
    with pytest.raises(SystemExit):
        cli.main()
    document = json.loads(capsys.readouterr().out)
    assert document["error"]["message"] == "the jobs folder cannot be read"


def test_jobs_lists_newest_first(served):
    first = harness.ask("agent", "one")
    second = harness.ask("agent", "two")
    listed = harness.job_list()
    assert [j.job for j in listed.jobs] == [second.job, first.job]
    assert harness.job_list(limit=1).jobs[0].job == second.job


def test_cli_ask_result_jobs(served):
    out = runner.invoke(app, ["harness", "ask", "agent", "do it", "--approval", "yolo", "--json"])
    assert out.exit_code == 0, out.output
    asked = json.loads(out.stdout)
    assert asked["state"] == "done" and "|yolo|" in asked["answer"]

    out = runner.invoke(app, ["harness", "result", asked["job"], "--json"])
    assert json.loads(out.stdout) == asked

    out = runner.invoke(app, ["harness", "ask", "agent", "CRASH"])
    assert out.exit_code == 1
    assert "failed" in out.stdout and "model server went away" in out.stdout

    out = runner.invoke(app, ["harness", "jobs"])
    assert out.exit_code == 0 and asked["job"] in out.stdout


def test_plain_text_harness_output_is_still_an_answer(served, tmp_path):
    folder = jobs.jobs_dir() / "abc123"
    folder.mkdir(parents=True)
    job = jobs.Job(
        id="abc123",
        harness="plain",
        prompt="hi",
        cwd=str(served),
        command=["x"],
        started_at="2026-12-03T00:00:00Z",
    )
    (folder / "job.json").write_text(job.model_dump_json())
    (folder / "out.jsonl").write_text("Just some text.\nSecond line.\n")
    (folder / "exit").write_text("0\n")
    result = harness.result("abc123")
    assert (result.state, result.answer) == ("done", "Just some text.\nSecond line.")


def _add_harness(name: str, script: str, output: str | None) -> None:
    """A harness that runs `script` with the prompt as its $0, its output read as `output`."""
    setting = f"output = {json.dumps(output)}\n" if output is not None else ""
    script = script.replace("{", "{{").replace("}", "}}")  # not placeholders
    path = config.config_path()
    path.write_text(
        path.read_text()
        + f"\n[harnesses.{name}]\ncommand = {json.dumps(['sh', '-c', script])}\nask = []\n"
        + setting
    )


# A line a stream-json reading would take as the answer, to show it is not read that way.
EVENT_LINE = json.dumps({"type": "result", "result": "the answer in an event"})


def test_a_text_harness_answers_with_its_whole_output(served):
    _add_harness("plain", f"echo said $0; echo '{EVENT_LINE}'", "text")
    result = harness.ask("plain", "write it")
    assert (result.state, result.ok, result.exit_code) == ("done", True, 0)
    assert result.answer == f"said write it\n{EVENT_LINE}"
    assert (result.turns, result.seconds, result.input_tokens) == (None, None, None)
    assert jobs.load(result.job).output == "text"
    assert harness.result(result.job) == result


def test_an_unknown_output_format_is_read_as_text(served):
    _add_harness("odd", f"echo said $0; echo '{EVENT_LINE}'", "yaml")
    result = harness.ask("odd", "write it")
    assert (result.state, result.answer) == ("done", f"said write it\n{EVENT_LINE}")
    assert jobs.load(result.job).output == "text"  # what it was read as, fixed for this job
    assert [jobs.output_format(n) for n in ("stream-json", "text", "yaml", "")] == [
        "stream-json",
        "text",
        "text",
        "text",
    ]


def test_without_the_setting_a_harness_is_read_as_stream_json(served):
    _add_harness("events", f"echo '{EVENT_LINE}'", None)
    result = harness.ask("events", "write it")
    assert (result.state, result.answer) == ("done", "the answer in an event")
    assert jobs.load(result.job).output == "stream-json"
    assert config.load().harnesses["qwen"].output == "stream-json"


def test_a_failed_text_harness_says_why(served):
    _add_harness("plain", "echo partial; echo the model went away >&2; exit 4", "text")
    result = harness.ask("plain", "write it")
    assert (result.state, result.ok, result.exit_code) == ("failed", False, 4)
    assert (result.answer, result.detail) == ("partial", "the model went away")

    _add_harness("mute", "true", "text")
    silent = harness.ask("mute", "write it")
    assert (silent.state, silent.answer, silent.detail) == (
        "failed",
        None,
        "exit code 0, no answer",
    )


def test_a_text_answer_is_the_output_as_printed_however_long(served):
    # Blank lines around it go; the indentation, the line ends and every line stay.
    script = "printf '\\n \\n    def f():\\r\\n\\f        return 1\\n'; seq 1 10005; echo"
    _add_harness("long", script, "text")
    result = harness.ask("long", "count")
    numbers = "\n".join(str(n) for n in range(1, 10006))
    assert (result.state, result.ok) == ("done", True)
    assert result.answer == f"    def f():\r\n\f        return 1\n{numbers}"


def test_a_text_answer_loses_blank_ends_and_survives_bad_bytes(served):
    cases = {
        "cr": ("printf '\\r\\r  x\\n'", "  x"),  # blank lines ended by a bare CR go too
        "spaces": ("printf 'x  \\n  y   \\n\\n'", "x  \n  y"),  # and blank space at the end
        "bytes": ("printf '\\377\\376 ok\\n'", "�� ok"),  # not UTF-8: replaced
    }
    for name, (script, answer) in cases.items():
        _add_harness(name, script, "text")
        result = harness.ask(name, "p")
        assert (name, result.state, result.answer) == (name, "done", answer)


def test_a_text_job_whose_output_is_gone_has_no_answer():
    folder = _job_folder("gone", exit_code=0)
    job = jobs.load("gone").model_copy(update={"output": "text"})
    (folder / "job.json").write_text(job.model_dump_json())
    (folder / "out.jsonl").unlink()
    result = harness.result("gone")
    assert (result.state, result.ok, result.answer) == ("failed", False, None)


def test_a_job_of_a_format_not_known_here_is_read_as_text():
    # A job.json written by a newer llmctl, naming a format added later.
    folder = _job_folder("newer", exit_code=0)
    job = jobs.load("newer").model_copy(update={"output": "yaml"})
    (folder / "job.json").write_text(job.model_dump_json())
    result = harness.result("newer")
    assert (result.state, result.answer) == ("done", (folder / "out.jsonl").read_text().strip())


def test_a_running_text_harness_reports_its_lines_so_far():
    folder = _job_folder("plainrun")
    job = jobs.load("plainrun").model_copy(update={"output": "text"})
    (folder / "job.json").write_text(job.model_dump_json())
    (folder / "out.jsonl").write_text(f"first\n\n{EVENT_LINE}\n")
    with open(folder / "lock", "w") as lock:  # the run, still holding it
        fcntl.flock(lock, fcntl.LOCK_EX)
        running = harness.result("plainrun")
    assert (running.state, running.detail) == ("running", f"2 lines so far; last: {EVENT_LINE}")


@pytest.mark.parametrize(
    ("exit_code", "copied", "meanwhile", "ends_as"),
    [
        (0, "", ("running", "0 lines so far"), "failed"),  # no answer copied yet
        (3, "partial\n", ("running", "1 lines so far; last: partial"), "failed"),
        (0, "an answer\n", ("done", None), "done"),  # already a success, as before
    ],
)
def test_a_text_job_with_an_exit_code_is_running_until_over_unless_already_a_success(
    exit_code, copied, meanwhile, ends_as
):
    # The wrapper has written its exit code while tee may still be copying the output.
    folder = _job_folder("copying", exit_code=exit_code)
    job = jobs.load("copying").model_copy(update={"output": "text"})
    (folder / "job.json").write_text(job.model_dump_json())
    (folder / "out.jsonl").write_text(copied)
    with open(folder / "lock", "w") as lock:  # the run, still holding it
        fcntl.flock(lock, fcntl.LOCK_EX)
        seen = harness.result("copying")
    assert (seen.state, seen.detail) == meanwhile
    assert not (folder / "summary.json").exists()  # kept only once the job is over
    assert harness.result("copying").state == ends_as
    assert (folder / "summary.json").exists()
