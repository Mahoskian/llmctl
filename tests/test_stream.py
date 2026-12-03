"""Following a harness task as it runs: ask --stream and result --follow."""

from __future__ import annotations

import fcntl
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import schema_problem
from typer.testing import CliRunner

from llmctl import cli
from llmctl.commands import harness, start
from llmctl.core import config, jobs
from llmctl.core.models import LlmctlError

pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
runner = CliRunner()

# llmctl as the installed command runs it, in a process of its own, so its stdout is a
# pipe that is read while it still runs.
LLMCTL = [sys.executable, "-c", "from llmctl.cli import main; main()"]


@pytest.fixture
def served(fake, tmp_path, monkeypatch):
    """A running (stand-in) server, with the test in a project directory."""
    start.run("good", timeout=20)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    return project


class Lines:
    """The lines a running llmctl prints, read as they come."""

    def __init__(self, *argv: str) -> None:
        self.process = subprocess.Popen(
            [*LLMCTL, *argv], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def next(self) -> dict:
        line = self._lines.get(timeout=20)
        assert line is not None, self.process.stderr.read()
        return json.loads(line)

    def rest(self) -> list[dict]:
        """Every line still to come, once it has exited."""
        lines = []
        while (line := self._lines.get(timeout=20)) is not None:
            lines.append(json.loads(line))
        self.process.wait(timeout=20)
        return lines

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=10)


def _well_formed(path: str, lines: list[dict], machine_interface: dict) -> None:
    """Each of `lines` is a line of the stream of `path` as the schema has it."""
    for line in lines:
        assert schema_problem(machine_interface, path, json.dumps(line), stream=True) is None


def _said(event: dict) -> str:
    return event["event"]["message"]["content"][0]["text"]


def test_ask_stream_prints_each_event_as_it_comes_and_the_result_last(
    served, tmp_path, machine_interface
):
    gate = tmp_path / "go"
    llmctl = Lines("harness", "ask", "agent", f"WAIT {gate}", "--stream")
    try:
        named, first, second = llmctl.next(), llmctl.next(), llmctl.next()
        # Both read while the task still waits on the gate, so it has not ended.
        assert llmctl.process.poll() is None
        assert [job.state for job in jobs.listing().jobs] == ["running"]
    finally:
        gate.touch()
        rest = llmctl.rest()
        llmctl.stop()
    assert (first["event"]["type"], second["event"]["type"]) == ("system", "assistant")
    assert _said(second) == "waiting"
    assert [line["event"]["type"] for line in rest[:-1]] == ["assistant", "result"]
    assert list(rest[-1]) == ["result"]
    result = rest[-1]["result"]
    assert (result["state"], result["ok"]) == ("done", True)
    assert result["answer"].startswith(f"WAIT {gate}|new|auto-edit")
    assert result == json.loads(harness.result(result["job"]).model_dump_json())
    assert named == {"job": result["job"]}  # first, so a reader can cancel or follow it
    assert llmctl.process.returncode == 0
    _well_formed("harness ask", [named, first, second, *rest], machine_interface)


def test_result_follow_streams_a_detached_task_until_it_ends(served, tmp_path, machine_interface):
    gate = tmp_path / "go"
    started = harness.ask("agent", f"WAIT {gate}", detach=True)
    llmctl = Lines("harness", "result", started.job, "--follow")
    try:
        named, first, second = llmctl.next(), llmctl.next(), llmctl.next()
        assert llmctl.process.poll() is None
        assert harness.result(started.job).state == "running"
    finally:
        gate.touch()
        rest = llmctl.rest()
        llmctl.stop()
    assert (first["event"]["type"], _said(second)) == ("system", "waiting")
    assert [line["event"]["type"] for line in rest[:-1]] == ["assistant", "result"]
    result = rest[-1]["result"]
    assert (result["job"], result["state"]) == (started.job, "done")
    assert named == {"job": started.job}
    assert llmctl.process.returncode == 0
    _well_formed("harness result", [named, first, second, *rest], machine_interface)


def test_ask_detached_with_stream_follows_it_and_a_later_follow_replays_it(served):
    out = runner.invoke(cli.app, ["harness", "ask", "agent", "do it", "-d", "--stream"])
    assert out.exit_code == 0, out.output
    streamed = [json.loads(line) for line in out.stdout.splitlines()]
    result = streamed[-1]["result"]
    assert result["state"] == "done"
    assert jobs.load(result["job"]).detached
    assert streamed[0] == {"job": result["job"]}
    assert [line["event"]["type"] for line in streamed[1:-1]] == [
        "system",
        "assistant",
        "result",
    ]

    again = runner.invoke(cli.app, ["harness", "result", result["job"], "-f"])
    assert again.exit_code == 0, again.output
    assert [json.loads(line) for line in again.stdout.splitlines()] == streamed


def test_a_failed_task_streams_its_result_last_and_exits_1(served):
    out = runner.invoke(cli.app, ["harness", "ask", "agent", "CRASH now", "--stream"])
    assert out.exit_code == 1
    streamed = [json.loads(line) for line in out.stdout.splitlines()]
    assert [line["event"]["type"] for line in streamed[1:-1]] == ["system"]
    result = streamed[-1]["result"]
    assert (result["state"], result["detail"]) == ("failed", "model server went away")


def test_a_task_stopped_while_it_is_followed_ends_its_stream_as_lost(served):
    started = harness.ask("agent", "SLOW task", detach=True)
    seen = []

    def cancel_once_it_thinks(event: dict) -> None:
        seen.append(event)
        if event.get("type") == "assistant":
            harness.cancel(started.job)

    finished = harness.result(started.job, on_event=cancel_once_it_thinks)
    assert finished.state == "lost"
    assert [event["type"] for event in seen] == ["system", "assistant"]


def _add_harness(name: str, script: str, output: str) -> None:
    """A harness that runs `script`, its output read as `output`."""
    path = config.config_path()
    command = json.dumps(["sh", "-c", script.replace("{", "{{").replace("}", "}}")])
    setting = f"command = {command}\nask = []\noutput = {json.dumps(output)}\n"
    path.write_text(path.read_text() + f"\n[harnesses.{name}]\n{setting}")


def test_a_text_harness_streams_each_line_of_its_output(served):
    # Blank lines too, and a last line with no newline after it.
    _add_harness("plain", 'printf \'one\\n\\n  two\\n{"type": "x"}\\nlast\'', "text")
    out = runner.invoke(cli.app, ["harness", "ask", "plain", "go", "--stream"])
    assert out.exit_code == 0, out.output
    streamed = [json.loads(line) for line in out.stdout.splitlines()]
    assert [line["event"] for line in streamed[1:-1]] == [
        {"type": "text", "text": "one"},
        {"type": "text", "text": ""},
        {"type": "text", "text": "  two"},
        {"type": "text", "text": '{"type": "x"}'},
        {"type": "text", "text": "last"},
    ]
    assert streamed[-1]["result"]["answer"] == 'one\n\n  two\n{"type": "x"}\nlast'


def test_a_stream_json_line_that_is_not_an_event_is_not_passed_on(served):
    script = "echo a warning; echo '[1]'; echo '{\"type\": \"result\"}'"
    _add_harness("mixed", script, "stream-json")
    out = runner.invoke(cli.app, ["harness", "ask", "mixed", "go", "--stream"])
    assert out.exit_code == 0, out.output
    streamed = [json.loads(line) for line in out.stdout.splitlines()]
    assert [line.get("event") for line in streamed[1:-1]] == [{"type": "result"}]


def test_a_stream_that_fails_ends_with_the_error_document_on_one_line(monkeypatch, capsys):
    failing = (["harness", "result", "nope", "--follow"], ["harness", "ask", "x", "y", "--stream"])
    for argv in failing:
        monkeypatch.setattr("sys.argv", ["llmctl", *argv])
        with pytest.raises(SystemExit):
            cli.main()
        stdout = capsys.readouterr().out
        assert stdout.count("\n") == 1 and stdout.endswith("\n")
        assert list(json.loads(stdout)) == ["error"]
    # Without the option, and without --json, there is still no error document.
    monkeypatch.setattr("sys.argv", ["llmctl", "harness", "result", "nope"])
    with pytest.raises(SystemExit):
        cli.main()
    assert capsys.readouterr().out == ""


def _running_job(job_id: str, output: str) -> Path:
    """The folder of a foreground job read as `output`, which the test runs itself."""
    folder = jobs.jobs_dir() / job_id
    folder.mkdir(parents=True)
    job = jobs.Job(
        id=job_id,
        harness="agent",
        prompt="hi",
        cwd=str(folder),
        command=["x"],
        started_at=datetime.now(UTC),
        output=output,
    )
    (folder / "job.json").write_text(job.model_dump_json())
    (folder / "out.jsonl").write_bytes(b"")
    return folder


def _follow_in_background(job_id: str) -> tuple[threading.Thread, list, list]:
    events, finished = [], []
    thread = threading.Thread(
        target=lambda: finished.append(jobs.follow(job_id, events.append)), daemon=True
    )
    thread.start()
    return thread, events, finished


def _write(folder: Path, data: bytes) -> None:
    with open(folder / "out.jsonl", "ab") as out:
        out.write(data)


def _until(condition) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_a_follower_passes_on_all_output_written_after_the_exit_code(monkeypatch):
    # The wrapper writes the exit code before tee has copied the last of the output, so
    # a follower that stopped at the exit code, or at a result event, would lose the rest.
    monkeypatch.setattr(jobs, "FOLLOW_INTERVAL", 0.02)
    folder = _running_job("copying", "stream-json")
    with open(folder / "lock", "w") as lock:  # the run, still holding it
        fcntl.flock(lock, fcntl.LOCK_EX)
        _write(folder, json.dumps({"type": "result", "result": "an answer"}).encode() + b"\n")
        (folder / "exit").write_text("0\n")
        thread, events, finished = _follow_in_background("copying")
        _until(lambda: len(events) == 1)
        time.sleep(0.2)
        assert thread.is_alive() and finished == []  # not over: tee still runs
        _write(folder, json.dumps({"type": "late"}).encode() + b"\n")
        _until(lambda: len(events) == 2)
    thread.join(timeout=10)
    assert [event["type"] for event in events] == ["result", "late"]
    assert (finished[0].state, finished[0].answer) == ("done", "an answer")


def test_a_follower_passes_on_a_line_written_in_pieces_once_and_whole(monkeypatch):
    monkeypatch.setattr(jobs, "FOLLOW_INTERVAL", 0.02)
    folder = _running_job("pieces", "text")
    with open(folder / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        thread, events, finished = _follow_in_background("pieces")
        _write(folder, b"first\ncaf" + "é".encode()[:1])  # a character cut in two
        _until(lambda: len(events) == 1)
        time.sleep(0.2)  # long enough for several reads of the half line
        _write(folder, "é".encode()[1:] + b" au lait\n")
        _until(lambda: len(events) == 2)
        (folder / "exit").write_text("0\n")
    thread.join(timeout=10)
    assert [event["text"] for event in events] == ["first", "café au lait"]
    assert finished[0].answer == "first\ncafé au lait"


def test_following_an_unknown_job_says_so():
    with pytest.raises(LlmctlError, match="unknown job 'nope'"):
        jobs.follow("nope", lambda event: None)
