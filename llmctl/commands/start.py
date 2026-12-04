"""`llmctl start` -- launch a model server, detached in tmux."""

from __future__ import annotations

import os

import typer

from ..core import config, server
from ..core.controller import START_TIMEOUT, Controller
from ..core.errors import ErrorCode
from ..core.models import LlmctlError, ServePlan, StartResult
from ..core.schema import results
from ..ui import views
from ..ui.console import emit, json_option


def plan(
    name: str,
    *,
    ctx: int | None = None,
    host: str | None = None,
    port: int | None = None,
    headroom: int | None = None,
    parallel: int | None = None,
    vision: bool = False,
) -> ServePlan:
    """How `name` would be served, without starting anything."""
    cfg = config.load()
    model = cfg.models.get(name)
    if model is None:
        known = ", ".join(cfg.models) or "none"
        raise LlmctlError(
            f"unknown model '{name}' (known: {known})", code=ErrorCode.MODEL_NOT_FOUND
        )
    return server.plan(
        cfg,
        name,
        model,
        ctx=ctx,
        host=host,
        port=port,
        headroom=headroom,
        parallel=parallel,
        vision=vision,
    )


def run(
    name: str,
    *,
    ctx: int | None = None,
    host: str | None = None,
    port: int | None = None,
    headroom: int | None = None,
    parallel: int | None = None,
    vision: bool = False,
    wait: bool = True,
    timeout: float = START_TIMEOUT,
) -> StartResult:
    """Start `name` in the background and, unless `wait` is off, wait until it
    answers. The result's state is running, loading (timed out or not waited
    for) or failed (it died while loading; `log_tail` says why)."""
    serve_plan = plan(
        name, ctx=ctx, host=host, port=port, headroom=headroom, parallel=parallel, vision=vision
    )
    return Controller(config.load()).start(serve_plan, wait=wait, timeout=timeout)


def foreground(serve_plan: ServePlan) -> None:
    """Replace this process with llama-server. Does not return on success."""
    for label, path, code in (
        ("llama-server", serve_plan.command[0], ErrorCode.SERVER_NOT_FOUND),
        ("model", str(serve_plan.file), ErrorCode.FILE_NOT_FOUND),
    ):
        if not os.path.exists(path):
            raise LlmctlError(f"{label} not found: {path}", code=code)
    if server.probe(serve_plan.url) is not None:
        raise LlmctlError(
            f"something is already serving on port {serve_plan.port}",
            code=ErrorCode.PORT_IN_USE,
        )
    os.execv(serve_plan.command[0], serve_plan.command)


@results(StartResult, ServePlan)
def command(
    name: str = typer.Argument(..., help="Model name, as shown by `llmctl model list`."),
    ctx: int | None = typer.Option(None, "--ctx", "-c", help="Context size in tokens."),
    port: int | None = typer.Option(None, "--port", "-p"),
    host: str | None = typer.Option(None, "--host"),
    headroom: int | None = typer.Option(None, "--headroom", help="VRAM in MiB to leave free."),
    parallel: int | None = typer.Option(
        None, "--parallel", help="Requests served at once; each gets an equal share of the context."
    ),
    vision: bool = typer.Option(False, "--vision", help="Load the model's image input component."),
    wait: bool = typer.Option(True, "--wait/--no-wait", help="Wait until the model has loaded."),
    timeout: float = typer.Option(START_TIMEOUT, "--timeout", help="Seconds to wait for loading."),
    in_foreground: bool = typer.Option(
        False, "--foreground", help="Run in this terminal instead of tmux (Ctrl-C stops it)."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the plan and exit."),
    as_json: bool = json_option(),
) -> None:
    """Start a model server in the background."""
    if dry_run or in_foreground:
        serve_plan = plan(
            name,
            ctx=ctx,
            host=host,
            port=port,
            headroom=headroom,
            parallel=parallel,
            vision=vision,
        )
        if dry_run:
            emit(serve_plan, as_json, views.show_plan)
            return
        foreground(serve_plan)
    result = run(
        name,
        ctx=ctx,
        host=host,
        port=port,
        headroom=headroom,
        parallel=parallel,
        vision=vision,
        wait=wait,
        timeout=timeout,
    )
    emit(result, as_json, views.show_start)
    if result.state == "failed":
        raise typer.Exit(1)
