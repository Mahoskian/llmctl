"""Start, watch and stop a (stand-in) server through tmux."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time

import pytest
from typer.testing import CliRunner

from llmctl.cli import app
from llmctl.commands import attach, logs, restart, start, status, stop
from llmctl.core import config
from llmctl.core.models import LlmctlError, StartResult
from llmctl.core.tmux import WINDOW, TmuxSession

pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
runner = CliRunner()


def test_start_status_stop(fake):
    assert status.run().state == "stopped"

    started = start.run("good", timeout=20)
    assert isinstance(started, StartResult)
    assert started.state == "running"
    assert started.load_seconds is not None

    current = status.run()
    assert (current.state, current.managed, current.model, current.ctx) == (
        "running",
        True,
        "good",
        4096,
    )
    assert current.url.endswith(str(fake))
    # Colour codes in the log file are stripped on the way out.
    assert "I server is listening" in logs.run().lines

    stopped = stop.run(timeout=10)
    assert (stopped.was_running, stopped.forced, stopped.model) == (True, False, "good")
    assert status.run().state == "stopped"
    assert stop.run().was_running is False


def test_stop_is_graceful_while_the_pane_is_in_copy_mode(fake):
    # Someone attached and scrolled back: a Ctrl-C pressed in the pane only leaves copy mode.
    start.run("good", timeout=20)
    window = f"={config.load().session}:{WINDOW}"
    subprocess.run(["tmux", "copy-mode", "-t", window], check=True)
    in_mode = ["tmux", "display-message", "-p", "-t", window, "#{pane_in_mode}"]
    assert subprocess.run(in_mode, capture_output=True, text=True).stdout.strip() == "1"

    stopped = stop.run(timeout=10)
    assert (stopped.was_running, stopped.forced) == (True, False)
    assert status.run().state == "stopped"


def _until(condition, seconds: float = 10) -> bool:
    began = time.monotonic()
    while not condition() and time.monotonic() - began < seconds:
        time.sleep(0.05)
    return condition()


def test_stop_kills_a_server_that_ignores_the_interrupt(fake):
    start.run("deaf", timeout=20)
    stopped = stop.run(timeout=1)
    assert (stopped.was_running, stopped.forced) == (True, True)
    # Killing the session does not wait for the server to exit, and with no session
    # status asks the port, which the dying server can still answer for a moment.
    assert _until(lambda: status.run().state == "stopped")


def test_interrupt_reaches_a_program_run_under_a_shell(fake, tmp_path):
    ready, interrupted = tmp_path / "ready", tmp_path / "interrupted"
    program = (
        "import pathlib, time\n"
        f"pathlib.Path({str(ready)!r}).touch()\n"
        "try:\n"
        "    time.sleep(30)\n"
        "except KeyboardInterrupt:\n"
        f"    pathlib.Path({str(interrupted)!r}).touch()\n"
    )
    session = TmuxSession(name=f"{config.load().session}-shell")
    # One argument, so tmux runs it with a shell, which stays to run `true` after it.
    session.create([f"{shlex.quote(sys.executable)} -c {shlex.quote(program)}; true"])
    began = time.monotonic()
    while not ready.exists() and time.monotonic() - began < 10:
        time.sleep(0.05)
    assert ready.exists()

    assert session.interrupt()
    while session.exists() and time.monotonic() - began < 10:
        time.sleep(0.05)
    assert interrupted.exists()
    assert not session.exists()


def test_interrupt_takes_the_oldest_pane_by_number_not_by_text(monkeypatch):
    # Pane ids count up across the whole tmux server, so %100 is younger than %99.
    listed = subprocess.CompletedProcess([], 0, stdout="%100 222 0\n%99 111 0\n", stderr="")
    monkeypatch.setattr(TmuxSession, "_run", lambda self, *args: listed)
    signalled = []
    monkeypatch.setattr(os, "killpg", lambda group, sig: signalled.append((group, sig)))

    assert TmuxSession(name="unused").interrupt()
    assert signalled == [(111, signal.SIGINT)]


def test_interrupt_leaves_a_pane_alone_once_its_program_exited(fake, tmp_path):
    # Under remain-on-exit the dead pane keeps its pid, which may name another process's
    # group by now. Here a child the program left behind keeps that group alive.
    ready, go, child = tmp_path / "ready", tmp_path / "go", tmp_path / "child"
    orphan = (
        "import os, signal, time\n"
        "signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        f"open({str(child)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(30)\n"
    )
    program = (
        "import pathlib, subprocess, sys, time\n"
        f"pathlib.Path({str(ready)!r}).touch()\n"
        f"while not pathlib.Path({str(go)!r}).exists():\n"
        "    time.sleep(0.05)\n"
        f"subprocess.Popen([sys.executable, '-c', {orphan!r}])\n"
        f"while not pathlib.Path({str(child)!r}).exists():\n"
        "    time.sleep(0.05)\n"
    )
    session = TmuxSession(name=f"{config.load().session}-dead")
    session.create([sys.executable, "-c", program])
    window = f"={session.name}:{WINDOW}"
    assert _until(ready.exists)
    subprocess.run(["tmux", "set-option", "-w", "-t", window, "remain-on-exit", "on"], check=True)
    go.touch()
    dead = ["tmux", "display-message", "-p", "-t", window, "#{pane_dead}"]
    try:
        assert _until(lambda: child.exists() and child.read_text() != "")
        assert _until(
            lambda: subprocess.run(dead, capture_output=True, text=True).stdout.strip() == "1"
        )
        assert session.interrupt() is False
    finally:
        if child.exists() and child.read_text():
            os.kill(int(child.read_text()), signal.SIGKILL)


def test_interrupt_signals_the_server_pane_when_another_is_split_in_before_it(fake, tmp_path):
    ready, interrupted = tmp_path / "ready", tmp_path / "interrupted"
    program = (
        "import pathlib, time\n"
        f"pathlib.Path({str(ready)!r}).touch()\n"
        "try:\n"
        "    time.sleep(30)\n"
        "except KeyboardInterrupt:\n"
        f"    pathlib.Path({str(interrupted)!r}).touch()\n"
    )
    session = TmuxSession(name=f"{config.load().session}-split")
    session.create([sys.executable, "-c", program])
    assert _until(ready.exists)
    # -b puts the new pane first in the window, ahead of the server's.
    split = ["tmux", "split-window", "-b", "-d", "-t", f"={session.name}:{WINDOW}", "sleep 30"]
    subprocess.run(split, check=True)

    assert session.interrupt()
    assert _until(interrupted.exists)


def test_start_refuses_when_already_running(fake):
    start.run("good", timeout=20)
    with pytest.raises(LlmctlError, match="already running"):
        start.run("good", timeout=20)


def test_failed_start_reports_the_log(fake):
    result = start.run("broken", timeout=20)
    assert result.state == "failed"
    assert "CUDA error: out of memory" in result.log_tail
    assert status.run().state == "stopped"
    # The log outlives the session.
    assert "CUDA error: out of memory" in logs.run().lines


def test_no_wait_returns_immediately_as_loading(fake):
    assert start.run("good", wait=False).state == "loading"


def test_restart_reuses_the_settings(fake):
    start.run("good", ctx=2048, timeout=20)
    again = restart.run(timeout=20)
    assert again.state == "running"
    assert again.plan.ctx == 2048
    assert status.run().ctx == 2048


def test_status_shows_the_context_each_slot_gets(fake):
    start.run("good", timeout=20)
    current = status.run()
    assert (current.ctx, current.parallel, current.slot_ctx) == (4096, 1, 4096)
    out = runner.invoke(app, ["status"])
    assert "context: 4,096\n" in out.stdout and "slots" not in out.stdout  # as before slots
    stop.run(timeout=10)

    start.run("good", parallel=2, timeout=20)
    current = status.run()
    # The whole context, and the share of it the server reports for one slot.
    assert (current.ctx, current.parallel, current.slot_ctx) == (4096, 2, 2048)
    out = runner.invoke(app, ["status"])
    assert "context: 4,096\nslots:   2 (2,048 context each)\n" in out.stdout
    document = json.loads(runner.invoke(app, ["status", "--json"]).stdout)
    assert (document["ctx"], document["parallel"], document["slot_ctx"]) == (4096, 2, 2048)


def test_status_shows_the_share_the_server_reports(fake):
    # A share the server rounds up (to 1,536), so it differs from the planned 1,500.
    result = runner.invoke(app, ["start", "good", "--ctx", "3000", "--parallel", "2"])
    assert result.exit_code == 0, result.output
    current = status.run()
    assert (current.ctx, current.parallel, current.slot_ctx) == (3000, 2, 1536)
    out = runner.invoke(app, ["status"])
    assert "context: 3,000\nslots:   2 (1,536 context each)\n" in out.stdout


def test_status_of_a_server_still_loading_shows_the_planned_slots(fake, monkeypatch):
    start.run("good", parallel=4, timeout=20)
    monkeypatch.setattr("llmctl.core.server.probe", lambda url: None)
    current = status.run()
    assert (current.state, current.ctx, current.parallel, current.slot_ctx) == (
        "loading",
        4096,
        4,
        1024,
    )


def test_status_of_one_slot_shows_the_context_the_server_reports(fake):
    # With ctx 0 the model sets the context; the stand-in reports 8,192 for it.
    path = config.config_path()
    path.write_text(path.read_text().replace("ctx = 4096", "ctx = 0"))
    start.run("good", timeout=20)
    current = status.run()
    assert (current.state, current.ctx, current.parallel, current.slot_ctx) == (
        "running",
        8192,
        1,
        None,
    )
    out = runner.invoke(app, ["status"])
    assert "context: 8,192\n" in out.stdout and "slots" not in out.stdout  # as before slots


def test_status_shows_no_share_for_a_model_that_sets_its_own_context(fake):
    path = config.config_path()
    path.write_text(path.read_text().replace("ctx = 4096", "ctx = 0\nparallel = 2"))
    start.run("good", timeout=20)
    current = status.run()
    # The server reports a share of the model's own context, but llmctl asked for none.
    assert (current.state, current.ctx, current.parallel, current.slot_ctx) == (
        "running",
        0,
        2,
        None,
    )
    out = runner.invoke(app, ["status"])
    assert "slots:   2\n" in out.stdout


def test_restart_keeps_the_slots_the_server_was_started_with(fake):
    start.run("good", parallel=2, timeout=20)
    # A changed setting is for the next start; restart repeats the last one.
    path = config.config_path()
    path.write_text(path.read_text().replace("ctx = 4096", "ctx = 4096\nparallel = 3"))
    again = restart.run(timeout=20)
    assert again.state == "running"
    assert (again.plan.parallel, again.plan.slot_ctx) == (2, 2048)
    assert again.plan.command[again.plan.command.index("--parallel") + 1] == "2"


def test_restart_and_attach_need_a_server(fake):
    with pytest.raises(LlmctlError, match="nothing to restart"):
        restart.run()
    with pytest.raises(LlmctlError, match="no server is running"):
        attach.run()


def test_start_checks_files_exist(fake, tmp_path):
    (tmp_path / "model.gguf").unlink()
    with pytest.raises(LlmctlError, match="model file not found"):
        start.run("good")


def test_cli_lifecycle_json(fake):
    out = runner.invoke(app, ["start", "good", "--timeout", "20", "--json"])
    assert out.exit_code == 0
    assert json.loads(out.stdout)["state"] == "running"

    out = runner.invoke(app, ["status", "--json"])
    assert out.exit_code == 0
    assert json.loads(out.stdout)["model"] == "good"

    out = runner.invoke(app, ["stop", "--json"])
    assert out.exit_code == 0
    assert json.loads(out.stdout) == {"was_running": True, "forced": False, "model": "good"}

    out = runner.invoke(app, ["status", "--json"])
    assert out.exit_code == 1
    assert json.loads(out.stdout)["state"] == "stopped"


def test_cli_failed_start_exits_nonzero(fake):
    out = runner.invoke(app, ["start", "broken", "--timeout", "20"])
    assert out.exit_code == 1
    assert "failed to start" in out.stdout
    assert "out of memory" in out.stdout
