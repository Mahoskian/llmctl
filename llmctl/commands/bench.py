"""`llmctl bench` -- measuring models: run, history, tools."""

from __future__ import annotations

import typer

from ..core import bench, config, gpu, server, toolcheck
from ..core.controller import START_TIMEOUT, Controller
from ..core.errors import ErrorCode
from ..core.models import BenchHistory, BenchResult, LlmctlError, RouterPlan, ToolCheck
from ..core.schema import results
from ..ui import views
from ..ui.console import emit, json_option

app = typer.Typer(no_args_is_help=True, help="Measure models and keep the results.")


def run(
    name: str,
    *,
    ctx: int | None = None,
    headroom: int | None = None,
    vision: bool = False,
    tools: bool = True,
    timeout: float = START_TIMEOUT,
) -> BenchResult:
    """Benchmark `name` and append the result to the history.

    If llmctl is already serving that model it is measured as it runs (and
    `ctx`, `headroom` and `vision` are ignored). If nothing is running, the
    model is started for the benchmark and stopped afterwards. A different
    model that is running is never interrupted.
    """
    cfg = config.load()
    model = cfg.models.get(name)
    if model is None:
        known = ", ".join(cfg.models) or "none"
        raise LlmctlError(
            f"unknown model '{name}' (known: {known})", code=ErrorCode.MODEL_NOT_FOUND
        )
    controller = Controller(cfg)
    record = controller.record() if controller.session.exists() else None

    started_here = False
    if record is not None and isinstance(record.plan, RouterPlan):
        raise LlmctlError("a router is running", code=ErrorCode.MODEL_RUNNING, hint="stop it first")
    if record is not None:
        if record.plan.model != name:
            raise LlmctlError(
                f"'{record.plan.model}' is running",
                code=ErrorCode.MODEL_RUNNING,
                hint="stop it first or benchmark that model",
            )
        plan = record.plan
        if server.probe(plan.url) is None:
            raise LlmctlError(
                f"'{name}' is still loading",
                code=ErrorCode.STILL_LOADING,
                hint="try again once it is running",
            )
        result = bench.new_result(name, str(plan.file), plan.ctx)
    else:
        # Trace-level logging is what makes the server report its GPU layer split. One slot:
        # a bench sends one request at a time, and more slots would only shrink its context.
        plan = server.plan(
            cfg,
            name,
            model,
            ctx=ctx,
            headroom=headroom,
            parallel=1,
            vision=vision,
            extra=["-lv", "4"],
        )
        started = controller.start(plan, timeout=timeout)
        if started.state != "running":
            tail = "; ".join(started.log_tail[-3:]) or "see 'llmctl logs'"
            controller.stop()
            raise LlmctlError(
                f"'{name}' did not start ({started.state}): {tail}", code=ErrorCode.START_FAILED
            )
        started_here = True
        result = bench.new_result(name, str(plan.file), plan.ctx)
        result.load_seconds = started.load_seconds
        if split := bench.layers(controller.logs(2000).lines):
            result.gpu_layers, result.total_layers = split

    try:
        bench.measure(plan.url, result)
        if tools:
            check = toolcheck.run(plan.url)
            result.tool_call_ok, result.tool_call_detail = check.ok, check.detail
        if resources := controller.resources():
            result.ram_mib, result.vram_mib = resources.ram_mib, resources.vram_mib
            if resources.gpu_total_mib is not None:  # else the others are unknown, not none
                result.other_vram_mib = sum(p.vram_mib for p in resources.others)
        elif card := gpu.info():
            result.other_vram_mib = sum(p.vram_mib for p in card.processes)
    finally:
        if started_here:
            controller.stop()
    bench.save(result)
    return result


def history(model: str | None = None) -> BenchHistory:
    """Past benchmark results, oldest first."""
    return bench.history(model)


def tools(*, host: str | None = None, port: int | None = None) -> ToolCheck:
    """Ask the running model for a tool call and judge whether it is well-formed."""
    status = Controller(config.load()).status(host=host, port=port)
    if status.state != "running":
        raise LlmctlError(
            f"no server is answering at {status.url} (state: {status.state})",
            code=ErrorCode.NOT_RUNNING,
        )
    # A router answers only a request that names one of its models, which the check does not.
    if status.models is not None:
        raise LlmctlError(
            "the server is a router",
            code=ErrorCode.MODEL_RUNNING,
            hint="start one model instead: 'llmctl start <model>'",
        )
    return toolcheck.run(status.url)


@app.command("run", no_args_is_help=True)
@results(BenchResult)
def run_command(
    name: str = typer.Argument(..., help="Model name, as shown by `llmctl model list`."),
    ctx: int | None = typer.Option(None, "--ctx", "-c", help="Context size in tokens."),
    headroom: int | None = typer.Option(None, "--headroom", help="VRAM in MiB to leave free."),
    vision: bool = typer.Option(False, "--vision", help="Load the model's image input component."),
    tools: bool = typer.Option(True, "--tools/--no-tools", help="Also run the tool-call check."),
    as_json: bool = json_option(),
) -> None:
    """Measure a model's speed and memory, and save the result."""
    result = run(name, ctx=ctx, headroom=headroom, vision=vision, tools=tools)
    emit(result, as_json, views.show_bench)


@app.command("history")
@results(BenchHistory)
def history_command(
    model: str | None = typer.Argument(None, help="Only this model's results."),
    as_json: bool = json_option(),
) -> None:
    """Show saved benchmark results side by side."""
    emit(history(model), as_json, views.show_history)


@app.command("tools")
@results(ToolCheck)
def tools_command(
    port: int | None = typer.Option(None, "--port", "-p"),
    host: str | None = typer.Option(None, "--host"),
    as_json: bool = json_option(),
) -> None:
    """Check that the running model can make a tool call."""
    result = tools(host=host, port=port)
    emit(result, as_json, views.show_check)
    if not result.ok:
        raise typer.Exit(1)
