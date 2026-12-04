"""`llmctl start` -- launch a model server, detached in tmux."""

from __future__ import annotations

import os

import typer
from typer.core import TyperCommand

from ..core import config, server
from ..core.controller import START_TIMEOUT, Controller, check_files, write_presets
from ..core.errors import ErrorCode
from ..core.models import LlmctlError, RouterPlan, ServePlan, StartResult
from ..core.schema import results
from ..ui import views
from ..ui.console import emit, json_option


class StartCommand(TyperCommand):
    """`start`, whose model may be left out only in router mode: otherwise it is run bare
    for its help and refuses a missing model as it always has. A config that states
    another mode than single, but fails to load, is reported once the command runs."""

    def parse_args(self, ctx, args: list[str]) -> list[str]:
        try:
            single = config.mode() == "single"
        except LlmctlError:  # no mode can be read: as without router mode
            single = True
        self.no_args_is_help = single
        for param in self.params:
            if param.name == "name":
                param.required = single
        return super().parse_args(ctx, args)


def plan(
    name: str | None = None,
    *,
    ctx: int | None = None,
    host: str | None = None,
    port: int | None = None,
    headroom: int | None = None,
    parallel: int | None = None,
    vision: bool = False,
) -> ServePlan | RouterPlan:
    """How `name` would be served, without starting anything. With no name, in router
    mode, every configured model from one router."""
    cfg = config.load()
    if name is None:
        if cfg.mode != "router":
            raise LlmctlError(
                "no model given",
                code=ErrorCode.INVALID_ARGUMENT,
                hint='name one, or set mode = "router" in the config to serve them all',
            )
        return server.router_plan(
            cfg,
            ctx=ctx,
            host=host,
            port=port,
            headroom=headroom,
            parallel=parallel,
            vision=vision,
        )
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
    name: str | None = None,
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
    for) or failed (it died while loading; `log_tail` says why). With no name, in
    router mode, a router of every configured model starts, and is running once it
    answers: each model loads on the first request that names it."""
    serve_plan = plan(
        name, ctx=ctx, host=host, port=port, headroom=headroom, parallel=parallel, vision=vision
    )
    return Controller(config.load()).start(serve_plan, wait=wait, timeout=timeout)


def foreground(serve_plan: ServePlan | RouterPlan) -> None:
    """Replace this process with llama-server. Does not return on success."""
    check_files(serve_plan, "model")
    if server.probe(serve_plan.url) is not None:
        raise LlmctlError(
            f"something is already serving on port {serve_plan.port}",
            code=ErrorCode.PORT_IN_USE,
        )
    if isinstance(serve_plan, RouterPlan):
        write_presets(serve_plan)
    os.execv(serve_plan.command[0], serve_plan.command)


@results(StartResult, ServePlan, RouterPlan)
def command(
    name: str | None = typer.Argument(
        None,
        help="Model name, as shown by `llmctl model list`. "
        'Left out with mode = "router" in the config: every model, from one router.',
    ),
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
