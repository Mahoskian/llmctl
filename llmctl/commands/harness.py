"""`llmctl harness` -- agent harnesses pointed at the server.

list, run, stop, ask, result, jobs (and jobs prune), cancel, env, add, remove, prune.
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import typer
from typer.core import TyperGroup

from ..core import config, harnesses, jobs, server
from ..core.controller import Controller
from ..core.errors import ErrorCode
from ..core.models import (
    AskResult,
    HarnessChange,
    HarnessEnv,
    HarnessList,
    HarnessSession,
    HarnessStop,
    JobList,
    JobPrune,
    LlmctlError,
    ServerStatus,
    StreamEvent,
    StreamJob,
    StreamResult,
)
from ..core.schema import results, streams
from ..ui import console, views
from ..ui.console import emit, emit_line, json_option, stream_option


class HarnessGroup(TyperGroup):
    """`harness`, with `jobs` listed beside `result` although it is a group."""

    def list_commands(self, ctx) -> list[str]:
        names = super().list_commands(ctx)  # typer puts groups after the plain verbs
        names.remove("jobs")
        names.insert(names.index("result") + 1, "jobs")
        return names


app = typer.Typer(
    cls=HarnessGroup,
    no_args_is_help=True,
    help="Open an agent harness against the running server.",
)

# `harness jobs` run bare lists the tasks; `harness jobs prune` removes old ones.
jobs_app = typer.Typer(help="List recent tasks, newest first, or prune old ones.")
app.add_typer(jobs_app, name="jobs")

# Everything after the first positional belongs to the harness, flags included.
PASS_THROUGH = {"allow_interspersed_args": False, "ignore_unknown_options": True}

_MODEL_HELP = "The model its requests are for: one of a router's, which a router needs."

# About 270 years; much more and the cut-off date falls before the year 1.
PRUNE_MAX_DAYS = 100_000


def env(
    *, host: str | None = None, port: int | None = None, model: str | None = None
) -> HarnessEnv:
    """The variables an OpenAI-compatible tool needs to talk to the server.

    `model` names the model its requests are for: one of a router's models, which a
    router needs, or the model a server of one model serves, which it may leave out.
    """
    status = Controller(config.load()).status(host=host, port=port)
    if status.state == "stopped":
        raise LlmctlError(
            f"no server is running at {status.url}",
            code=ErrorCode.NOT_RUNNING,
            hint="start one with 'llmctl start'",
        )
    model = _model(status, model)
    base = f"{status.url}/v1"
    return HarnessEnv(
        url=base,
        model=model,
        variables={
            "OPENAI_BASE_URL": base,
            "OPENAI_API_BASE": base,  # the older spelling some tools still read
            "OPENAI_API_KEY": "llmctl",  # llama-server does not check it; tools want one set
            "OPENAI_MODEL": model,
        },
    )


def _model(status: ServerStatus, model: str | None) -> str:
    """The model id requests to the server in `status` are to name, picked by `model`."""
    if status.models is not None:  # a router: each request names the model it is for
        names = ", ".join(listed.name for listed in status.models) or "none"
        if model is None:
            raise LlmctlError(
                "the server is a router of several models: name one with --model",
                code=ErrorCode.INVALID_ARGUMENT,
                hint=f"its models: {names}",
            )
        if model not in {listed.name for listed in status.models}:
            raise LlmctlError(
                f"the router has no model '{model}' (known: {names})",
                code=ErrorCode.MODEL_NOT_FOUND,
            )
        return model
    served = server.model_id(status.url) or status.model or "local"
    if model is not None and model not in (served, status.model):
        raise LlmctlError(
            f"the server serves '{served}', not '{model}'",
            code=ErrorCode.MODEL_NOT_FOUND,
            hint='start that model instead, or a router of every model (mode = "router")',
        )
    return served


def list_() -> HarnessList:
    """The harnesses `run` can open by name: installed or not, open or not."""
    return harnesses.listing()


def resolve(argv: list[str], settings: HarnessEnv) -> list[str]:
    """The command `run` would execute for `argv`."""
    return harnesses.resolve(argv, settings)[1]


def run(
    argv: list[str],
    *,
    host: str | None = None,
    port: int | None = None,
    model: str | None = None,
    tmux: bool = True,
    attach: bool = True,
) -> HarnessSession | None:
    """Open a harness against the running server.

    `argv` is a harness name plus extra arguments for it (`["qwen"]`), or any
    command (`["python", "agent.py"]`).

    By default it opens in its own tmux session (deep scrollback, survives the
    terminal closing) in the current directory, and attaches to it; an already
    open session is attached to instead of started twice. With `attach` off the
    session is returned without taking over the terminal. With `tmux` off the
    harness replaces this process and nothing is returned. `model` picks the
    model, as `env()` does.
    """
    if not argv:
        raise LlmctlError(
            "nothing to run: give a harness name or a command", code=ErrorCode.INVALID_ARGUMENT
        )
    settings = env(host=host, port=port, model=model)
    name, command = harnesses.resolve(argv, settings)
    if not tmux:
        if shutil.which(command[0]) is None:
            raise LlmctlError(f"command not found: {command[0]}", code=ErrorCode.COMMAND_NOT_FOUND)
        os.environ.update(settings.variables)
        os.execvp(command[0], command)
        return None
    session = harnesses.open_session(name, command, settings, model=model)
    if attach:
        harnesses.session_for(config.load(), name).attach()
    return session


def stop(name: str) -> HarnessStop:
    """Close a harness's tmux session."""
    return harnesses.stop(name)


def ask(
    name: str,
    prompt: str,
    *,
    resume: str | None = None,
    approval: str | None = None,
    worktree: str | None = None,
    detach: bool = False,
    extra: list[str] | None = None,
    host: str | None = None,
    port: int | None = None,
    model: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_job: Callable[[str], None] | None = None,
) -> AskResult:
    """Hand one task to a harness, with no terminal involved.

    Runs in the current directory until the harness finishes and returns its
    answer. `resume` continues an earlier conversation: give a job id (it then
    runs where that job ran) or the harness's own session id. `approval` sets
    how much it may do unasked; the default lets it edit files but not run
    shell commands. `worktree` makes it work in a git worktree of that name.
    With `detach` it starts in tmux and returns at once with state "running";
    read it later with `result()`. With `on_event`, each event of its output is
    passed to it as it is written, and it returns once the task is over, even
    with `detach`; `on_job` is given the job's id before the first event. Its
    `warnings` name any other job still running on the same server, which makes
    both slow. `model` picks the model, as `env()` does.
    """
    settings = env(host=host, port=port, model=model)
    job = jobs.build(
        name, prompt, settings, resume=resume, approval=approval, worktree=worktree, extra=extra
    )
    if shutil.which(job.command[0]) is None:
        raise LlmctlError(f"command not found: {job.command[0]}", code=ErrorCode.COMMAND_NOT_FOUND)
    warnings = jobs.busy_warnings(settings.url)  # before it starts: the others may end first
    outcome = jobs.run(job, settings, detach=detach, on_event=on_event, on_job=on_job)
    outcome.warnings = warnings
    return outcome


def result(
    job: str,
    *,
    wait: bool = False,
    timeout: float = 3600.0,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_job: Callable[[str], None] | None = None,
) -> AskResult:
    """Where a task stands. With `wait`, block until it is no longer running.

    With `on_event`, each event of its output, from the first, is passed to it as
    it is written, and it returns once the task is over, with no timeout; `on_job`
    is given the job's id first, once it is known to exist.
    """
    if on_event is not None:
        return jobs.follow(job, on_event, on_job=on_job)
    began = time.monotonic()
    current = jobs.result(job)
    while wait and current.state == "running" and time.monotonic() - began < timeout:
        time.sleep(2)
        current = jobs.result(job)
    return current


def job_list(limit: int = 20) -> JobList:
    """Recent tasks, newest first."""
    return jobs.listing(limit)


def job_prune(days: int = 30) -> JobPrune:
    """Remove finished tasks started more than `days` days ago; running ones stay."""
    if not 1 <= days <= PRUNE_MAX_DAYS:
        raise LlmctlError(
            f"days must be from 1 to {PRUNE_MAX_DAYS}, not {days}", code=ErrorCode.INVALID_ARGUMENT
        )
    return jobs.prune(timedelta(days=days))


def cancel(job: str) -> AskResult:
    """Stop a detached task that is still running."""
    return jobs.cancel(job)


def add(name: str, command: list[str]) -> HarnessChange:
    """Define a harness in the config."""
    return harnesses.add(name, command)


def remove(name: str) -> HarnessChange:
    """Remove a config-defined harness."""
    return harnesses.remove(name)


def prune() -> HarnessChange:
    """Remove config-defined harnesses whose program is not installed."""
    return harnesses.prune()


@app.command("list")
@results(HarnessList)
def list_command(
    as_json: bool = json_option(),
) -> None:
    """Show the harnesses that can be opened by name."""
    emit(list_(), as_json, views.show_harnesses)


@app.command("run", no_args_is_help=True, context_settings=PASS_THROUGH)
@results(HarnessSession)
def run_command(
    argv: list[str] = typer.Argument(None, help="A harness name (see `list`) or a command."),
    port: int | None = typer.Option(None, "--port", "-p"),
    host: str | None = typer.Option(None, "--host"),
    model: str | None = typer.Option(None, "--model", "-m", help=_MODEL_HELP),
    tmux: bool = typer.Option(True, "--tmux/--no-tmux", help="Open it in its own tmux session."),
    detach: bool = typer.Option(False, "--detach", "-d", help="Start it without attaching."),
    as_json: bool = json_option("Machine-readable output (with -d)."),
) -> None:
    """Open a harness in tmux, in this directory, against the running server.

    llmctl harness run qwen            a configured harness, by name
    llmctl harness run qwen -p "hi"    extra arguments go to the harness
    llmctl harness run -- my-agent     any other command, with the variables set

    Options for llmctl itself go before the harness name. Detach with Ctrl-b d;
    running it again re-attaches.
    """
    result = run(argv or [], host=host, port=port, model=model, tmux=tmux, attach=not detach)
    if result is not None:
        emit(result, as_json, views.show_harness_session)


@app.command("stop", no_args_is_help=True)
@results(HarnessStop)
def stop_command(
    name: str = typer.Argument(..., help="Harness name."),
    as_json: bool = json_option(),
) -> None:
    """Close a harness's tmux session."""
    emit(stop(name), as_json, views.show_harness_stop)


# The options that make a command stream, each named once: its schema reads the name here.
_STREAM = stream_option(
    "--stream", help="Print each event as a JSON line as it comes, then the result; with -d too."
)
_FOLLOW = stream_option(
    "--follow",
    "-f",
    help="Print each event as a JSON line, from the first, until it ends; then the result.",
)
_STREAM_LINES = (StreamJob, StreamEvent, StreamResult)


@app.command("ask", no_args_is_help=True)
@results(AskResult)
@streams(_STREAM, *_STREAM_LINES)
def ask_command(
    name: str = typer.Argument(..., help="Harness name."),
    prompt: str = typer.Argument(..., help="The task, as one quoted argument."),
    resume: str | None = typer.Option(
        None, "--resume", "-r", help="Continue a conversation: a job id or a session id."
    ),
    approval: str | None = typer.Option(
        None, "--approval", help="What it may do unasked, e.g. plan, auto-edit, yolo."
    ),
    worktree: str | None = typer.Option(
        None, "--worktree", help="Work in a git worktree of this name instead of in place."
    ),
    detach: bool = typer.Option(False, "--detach", "-d", help="Start it in tmux and return."),
    stream: bool = _STREAM,
    port: int | None = typer.Option(None, "--port", "-p"),
    host: str | None = typer.Option(None, "--host"),
    model: str | None = typer.Option(None, "--model", "-m", help=_MODEL_HELP),
    as_json: bool = json_option(),
) -> None:
    """Hand a harness one task and get its answer, with no terminal involved.

    llmctl harness ask qwen "add tests for calc.py"
    llmctl harness ask qwen -r <job> "now fix the failing one"
    llmctl harness ask qwen -d "long task"     then: llmctl harness result <job>
    llmctl harness ask qwen --stream "task"    one JSON line per event, the result last
    """
    outcome = ask(
        name,
        prompt,
        resume=resume,
        approval=approval,
        worktree=worktree,
        detach=detach,
        host=host,
        port=port,
        model=model,
        on_event=_print_event if stream else None,
        on_job=_print_job if stream else None,
    )
    if stream:
        emit_line(StreamResult(result=outcome))
    else:
        emit(outcome, as_json, views.show_ask)
    if outcome.state in ("failed", "lost"):
        raise typer.Exit(1)


def _print_job(job: str) -> None:
    emit_line(StreamJob(job=job))


def _print_event(event: dict[str, Any]) -> None:
    emit_line(StreamEvent(event=event))


@app.command("result", no_args_is_help=True)
@results(AskResult)
@streams(_FOLLOW, *_STREAM_LINES)
def result_command(
    job: str = typer.Argument(..., help="Job id, as printed by `ask`."),
    wait: bool = typer.Option(False, "--wait", "-w", help="Block until it has finished."),
    follow: bool = _FOLLOW,
    as_json: bool = json_option(),
) -> None:
    """Show where a task stands, and its answer once it has one."""
    outcome = result(
        job,
        wait=wait,
        on_event=_print_event if follow else None,
        on_job=_print_job if follow else None,
    )
    if follow:
        emit_line(StreamResult(result=outcome))
    else:
        emit(outcome, as_json, views.show_ask)
    if outcome.state in ("failed", "lost"):
        raise typer.Exit(1)


@jobs_app.callback(invoke_without_command=True)
@results(JobList)
def jobs_command(
    ctx: typer.Context,
    limit: int | None = typer.Option(
        None, "--limit", "-n", help="How many to show (default 20).", show_default=False
    ),
    as_json: bool = json_option("Machine-readable output, of the listing or of prune."),
) -> None:
    """List recent tasks, newest first."""
    if ctx.invoked_subcommand is None:
        emit(job_list(20 if limit is None else limit), as_json, views.show_jobs)
    elif limit is not None:  # refused rather than ignored: prune takes no limit
        raise typer.BadParameter(
            f"it limits the listing; 'jobs {ctx.invoked_subcommand}' takes none",
            param_hint="'--limit'",
        )


@jobs_app.command("prune")
@results(JobPrune)
def jobs_prune_command(
    ctx: typer.Context,
    days: int = typer.Option(
        30,
        "--days",
        min=1,
        max=PRUNE_MAX_DAYS,
        help="Remove finished tasks started more than this many days ago.",
    ),
    as_json: bool = json_option(),
) -> None:
    """Remove old finished tasks and their output; running ones are kept."""
    if ctx.parent.params["as_json"]:  # `jobs --json prune` asks for it too
        # prune's own --json, parsed after the group's, noted False for a failure
        as_json = console.json_requested = True
    emit(job_prune(days), as_json, views.show_job_prune)


@app.command("cancel", no_args_is_help=True)
@results(AskResult)
def cancel_command(
    job: str = typer.Argument(..., help="Job id."),
    as_json: bool = json_option(),
) -> None:
    """Stop a detached task that is still running."""
    emit(cancel(job), as_json, views.show_ask)


@app.command("env")
@results(HarnessEnv)
def env_command(
    port: int | None = typer.Option(None, "--port", "-p"),
    host: str | None = typer.Option(None, "--host"),
    model: str | None = typer.Option(None, "--model", "-m", help=_MODEL_HELP),
    as_json: bool = json_option(),
) -> None:
    """Print the variables that point a harness at the server.

    Load them into your shell with: eval "$(llmctl harness env)"
    """
    emit(env(host=host, port=port, model=model), as_json, views.show_env)


@app.command("add", no_args_is_help=True, context_settings=PASS_THROUGH)
@results(HarnessChange)
def add_command(
    name: str = typer.Argument(..., help="Name to open it by."),
    command: list[str] = typer.Argument(..., help="Its command; may use {url} {model} {key}."),
    as_json: bool = json_option(),
) -> None:
    """Define a harness: llmctl harness add mine my-agent --url {url} --model {model}"""
    emit(add(name, command), as_json, lambda r: views.show_harness_change(r, "Added"))


@app.command("remove", no_args_is_help=True)
@results(HarnessChange)
def remove_command(
    name: str = typer.Argument(..., help="Harness name."),
    as_json: bool = json_option(),
) -> None:
    """Remove a harness you defined from the config."""
    emit(remove(name), as_json, lambda r: views.show_harness_change(r, "Removed"))


@app.command("prune")
@results(HarnessChange)
def prune_command(
    as_json: bool = json_option(),
) -> None:
    """Remove harnesses you defined whose program is not installed."""
    emit(prune(), as_json, lambda r: views.show_harness_change(r, "Pruned"))
