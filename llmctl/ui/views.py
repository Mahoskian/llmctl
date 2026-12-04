"""Human-readable rendering of each command's result."""

from __future__ import annotations

import shlex
import sys

from rich.markup import escape
from rich.table import Table

from ..core.models import (
    AddResult,
    AskResult,
    BenchHistory,
    BenchResult,
    HarnessChange,
    HarnessEnv,
    HarnessList,
    HarnessSession,
    HarnessStop,
    JobList,
    JobPrune,
    LogTail,
    ModelList,
    PruneResult,
    RemoveResult,
    RouterModel,
    RouterPlan,
    ScanResult,
    SchemaDocument,
    ServePlan,
    ServerStatus,
    StartResult,
    StopResult,
    ToolCheck,
)
from .console import console

STATE_STYLE = {"running": "green", "loading": "yellow", "failed": "red", "stopped": "dim"}
JOB_STYLE = {"running": "yellow", "done": "green", "failed": "red", "lost": "red"}


def _plain(text: str) -> None:
    console.print(text, highlight=False, markup=False, soft_wrap=True)


def _state(state: str) -> str:
    return f"[{STATE_STYLE[state]}]{state}[/]"


def _duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    if days:
        return f"{days}d {hours}h {minutes}m"
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m {secs}s" if minutes else f"{secs}s"


def _gb(mib: float) -> str:
    return f"{mib / 1024:.1f} GB"


def _or_dash(value: object, suffix: str = "") -> str:
    return "-" if value is None else f"{value}{suffix}"


def show_schema(result: SchemaDocument) -> None:
    # A schema is for programs to read, so a person gets the same JSON, unstyled.
    sys.stdout.write(result.model_dump_json(indent=2) + "\n")


def show_models(result: ModelList) -> None:
    table = Table()
    for column in ("name", "context", "size", "file"):
        table.add_column(column)
    for m in result.models:
        size = f"{m.size_bytes / 1e9:.1f} GB" if m.size_bytes is not None else "[red]missing[/red]"
        table.add_row(m.name, f"{m.ctx:,}", size, str(m.file))
    console.print(table)
    _plain(f"config: {result.config_path}")
    if any(m.size_bytes is None for m in result.models):
        _plain("Some files are missing; 'llmctl model prune' removes those entries.")


def show_plan(result: ServePlan | RouterPlan) -> None:
    _plain(shlex.join(result.command))
    if isinstance(result, RouterPlan):
        # As shell comments, so the output stays a command a shell takes. Run by hand, that
        # command reads the file as the last real start wrote it: a dry run writes nothing.
        _plain(f"# {result.presets_file}, written at start:")
        for line in result.presets.splitlines():
            _plain(f"#   {line}" if line else "#")
        return
    if result.parallel > 1:
        # A shell comment, so the plan still runs when piped to a shell.
        if result.slot_ctx is None:  # ctx 0: the model sets the context
            _plain(f"# {result.parallel} slots, each with an equal share of the context")
        else:
            _plain(f"# {result.parallel} slots, {result.slot_ctx:,} tokens of context each")


def show_start(result: StartResult) -> None:
    plan = result.plan
    if isinstance(plan, RouterPlan):
        _show_router_start(result, plan)
    elif result.state == "running":
        console.print(
            f"[green]{plan.model} is running[/] at {plan.url} "
            f"(context {plan.ctx:,}, loaded in {result.load_seconds}s)",
            highlight=False,
        )
    elif result.state == "loading":
        console.print(
            f"[yellow]{plan.model} is still loading[/] at {plan.url}. "
            "Check with 'llmctl status' or watch with 'llmctl attach'.",
            highlight=False,
        )
    else:
        console.print(f"[red]{plan.model} failed to start.[/] Last log lines:", highlight=False)
        _show_log_tail(result)

    for warning in result.warnings:
        console.print(f"[yellow]warning:[/] {warning}", highlight=False)


def _show_router_start(result: StartResult, plan: RouterPlan) -> None:
    names = ", ".join(model.name for model in plan.models)
    if result.state == "running":
        console.print(
            f"[green]The router is running[/] at {plan.url} (up in {result.load_seconds}s), "
            f"serving {escape(names)}. Each loads on the first request that names it.",
            highlight=False,
        )
    elif result.state == "loading":
        console.print(
            f"[yellow]The router is still starting[/] at {plan.url}. "
            "Check with 'llmctl status' or watch with 'llmctl attach'.",
            highlight=False,
        )
    else:
        console.print("[red]The router failed to start.[/] Last log lines:", highlight=False)
        _show_log_tail(result)


def _show_log_tail(result: StartResult) -> None:
    for line in result.log_tail:
        _plain(f"  {line}")
    _plain(f"full log: {result.log_path}")


def show_stop(result: StopResult) -> None:
    if not result.was_running:
        _plain("Nothing was running.")
        return
    how = "had to be killed" if result.forced else "stopped"
    _plain(f"{result.model or 'server'} {how}.")


def show_status(result: ServerStatus) -> None:
    if result.state == "stopped":
        _plain(f"Nothing is serving on {result.url}.")
        return
    console.print(f"state:   {_state(result.state)}", highlight=False)
    rows = [("url", result.url), ("model", result.model), ("file", result.file)]
    rows.append(("context", f"{result.ctx:,}" if result.ctx else None))
    if result.parallel and result.parallel > 1:
        share = f" ({result.slot_ctx:,} context each)" if result.slot_ctx else ""
        rows.append(("slots", f"{result.parallel}{share}"))
    if result.models is not None:  # a router
        loaded = [model.name for model in result.models if model.state == "loaded"]
        rows.append(("loaded", ", ".join(loaded) or "none yet"))
        rows.append(("models", ", ".join(_router_model(model) for model in result.models)))
    if result.uptime_seconds is not None:
        rows.append(("uptime", _duration(result.uptime_seconds)))
    rows += [("session", result.session), ("log", result.log_path)]
    for key, value in rows:
        if value is not None:
            _plain(f"{key + ':':<8} {value}")
    if res := result.resources:
        if res.ram_mib is not None:
            _plain(f"{'ram:':<8} {_gb(res.ram_mib)}")
        if res.vram_mib is not None and res.gpu_total_mib:
            _plain(f"{'vram:':<8} {_gb(res.vram_mib)} of {_gb(res.gpu_total_mib)}")
        for other in res.others:
            _plain(f"{'':<8} {other.name} is also holding {_gb(other.vram_mib)} of VRAM")
        if len(res.gpus) > 1:  # one card: its total is already on the vram line
            for card in res.gpus:
                used = f"{_gb(card.used_mib)} of {_gb(card.total_mib)} in use"
                _plain(f"{f'gpu {card.index}:':<8} {card.name}, {used}")
    if not result.managed:
        _plain("This server was not started by llmctl, so stop/restart/attach do not apply.")


def _router_model(model: RouterModel) -> str:
    """A router's model, with its state when it is neither loaded, which `loaded` says,
    nor unloaded, the state of every model nothing has asked for yet."""
    if model.exit_code is not None:
        return f"{model.name} (failed to load, exit code {model.exit_code})"
    if model.state in ("loaded", "unloaded", None):
        return model.name
    return f"{model.name} ({model.state})"


def show_logs(result: LogTail) -> None:
    if not result.lines:
        _plain(f"No log lines in {result.path}.")
        return
    for line in result.lines:
        _plain(line)


def show_check(result: ToolCheck) -> None:
    mark = "[green]pass[/]" if result.ok else "[red]fail[/]"
    console.print(f"tool call: {mark} ({result.detail})", highlight=False)
    if result.tool:
        _plain(f"called:    {result.tool}({result.arguments})")
    if not result.ok and result.content:
        _plain(f"reply:     {result.content}")
    if result.seconds is not None:
        _plain(f"took:      {result.seconds}s")


def _bench_row(r: BenchResult) -> list[str]:
    layers = f"{r.gpu_layers}/{r.total_layers}" if r.gpu_layers is not None else "-"
    tools = "-" if r.tool_call_ok is None else ("pass" if r.tool_call_ok else "FAIL")
    return [
        r.at.astimezone().strftime("%m-%d %H:%M"),
        r.model,
        f"{r.ctx:,}",
        _or_dash(r.gen_tokens_per_s),
        "-" if r.prompt_tokens_per_s is None else f"{r.prompt_tokens_per_s:.0f}",
        _gb(r.vram_mib) if r.vram_mib is not None else "-",
        _gb(r.ram_mib) if r.ram_mib is not None else "-",
        layers,
        _gb(r.other_vram_mib) if r.other_vram_mib else "-",
        tools,
    ]


def _bench_table(results: list[BenchResult]) -> None:
    table = Table()
    for column in (
        "when", "model", "context", "gen tok/s", "prompt tok/s",
        "vram", "ram", "gpu layers", "other vram", "tools",
    ):  # fmt: skip
        table.add_column(column)
    for r in results:
        table.add_row(*_bench_row(r))
    console.print(table)


def show_bench(result: BenchResult) -> None:
    _bench_table([result])
    if result.tool_call_ok is False:
        _plain(f"tool call failed: {result.tool_call_detail}")


def show_history(result: BenchHistory) -> None:
    if not result.results:
        _plain("No benchmarks saved yet. Run 'llmctl bench run <model>'.")
        return
    _bench_table(result.results)


def show_env(result: HarnessEnv) -> None:
    # Plain `export` lines so that eval "$(llmctl harness env)" works.
    for key, value in result.variables.items():
        print(f"export {key}={shlex.quote(value)}")


def show_add(result: AddResult) -> None:
    _plain(f"Added '{result.name}' (context {result.ctx:,}) to {result.config_path}")
    if result.mmproj:
        _plain(f"vision component: {result.mmproj.name}")


def show_scan(result: ScanResult) -> None:
    if not result.entries:
        _plain(f"No model files under {result.directory}.")
        return
    table = Table()
    for column in ("status", "name", "size", "file"):
        table.add_column(column)
    for e in result.entries:
        status = (
            "[green]added[/]" if e.added else ("configured" if e.configured else "[yellow]new[/]")
        )
        table.add_row(status, e.name, f"{e.size_bytes / 1e9:.1f} GB", str(e.file))
    console.print(table)
    if any(not e.configured and not e.added for e in result.entries):
        _plain("Register the new ones with 'llmctl model scan --add' or 'llmctl model add <file>'.")


def show_remove(result: RemoveResult) -> None:
    _plain(f"Removed '{result.name}' from {result.config_path}")
    if result.deleted:
        for path in result.deleted:
            _plain(f"deleted {path}")
        _plain(f"freed {result.freed_bytes / 1e9:.1f} GB")
    elif result.file.exists():
        _plain(f"The file is still on disk: {result.file}")


def show_prune(result: PruneResult) -> None:
    if not result.removed:
        _plain("Nothing to prune: every configured model's file exists.")
        return
    _plain(f"Removed {len(result.removed)} missing: {', '.join(result.removed)}")


def show_harnesses(result: HarnessList) -> None:
    table = Table()
    for column in ("name", "installed", "open in", "source", "command"):
        table.add_column(column)
    for h in result.harnesses:
        installed = "[green]yes[/]" if h.installed else "[red]no[/]"
        source = "built in" if h.builtin else "config"
        table.add_row(h.name, installed, h.session or "-", source, shlex.join(h.command))
    console.print(table)
    _plain("Open one with 'llmctl harness run <name>'; define more with 'llmctl harness add'.")


def show_harness_session(result: HarnessSession) -> None:
    verb = "Started" if result.created else "Already open:"
    _plain(f"{verb} {result.name} in tmux session '{result.session}' ({result.cwd})")
    _plain(f"Attach with 'llmctl harness run {result.name}'.")


def show_harness_stop(result: HarnessStop) -> None:
    if result.was_running:
        _plain(f"Closed {result.name} (tmux session '{result.session}').")
    else:
        _plain(f"{result.name} was not open.")


def show_harness_change(result: HarnessChange, verb: str) -> None:
    if not result.names:
        _plain("Nothing to do.")
        return
    _plain(f"{verb} {', '.join(result.names)} in {result.config_path}")


def show_ask(result: AskResult) -> None:
    state = f"[{JOB_STYLE[result.state]}]{result.state}[/]"
    console.print(f"job {result.job} ({result.harness}): {state}", highlight=False)
    if result.answer:
        _plain("")
        _plain(result.answer)
        _plain("")
    if result.detail:
        _plain(result.detail)
    facts = []
    if result.seconds is not None:
        facts.append(_duration(result.seconds))
    if result.turns is not None:
        facts.append(f"{result.turns} turns")
    if result.input_tokens is not None:
        facts.append(f"{result.input_tokens:,} tokens in, {result.output_tokens or 0:,} out")
    if facts:
        _plain(", ".join(facts))
    if result.denials:
        _plain(f"refused under '{result.approval}' approval: {', '.join(result.denials)}")
    if result.state == "running":
        _plain(f"check: llmctl harness result {result.job}")
        if result.tmux_session:  # a foreground task in flight has none
            _plain(f"watch: tmux attach -t {result.tmux_session}")
    elif result.state == "done":
        _plain(f'continue: llmctl harness ask {result.harness} -r {result.job} "..."')
    for warning in result.warnings:  # it names harnesses, so markup is escaped
        console.print(f"[yellow]warning:[/] {escape(warning)}", highlight=False, soft_wrap=True)


def show_jobs(result: JobList) -> None:
    if not result.jobs:
        _plain("No tasks yet. Hand one over with 'llmctl harness ask <harness> \"...\"'.")
        return
    table = Table()
    for column in ("job", "when", "harness", "state", "took", "prompt"):
        table.add_column(column)
    for job in result.jobs:
        prompt = job.prompt if len(job.prompt) <= 60 else job.prompt[:57] + "..."
        table.add_row(
            job.job,
            job.started_at.astimezone().strftime("%m-%d %H:%M"),
            job.harness,
            f"[{JOB_STYLE[job.state]}]{job.state}[/]",
            _duration(job.seconds) if job.seconds is not None else "-",
            prompt.replace("\n", " "),
        )
    console.print(table)


def show_job_prune(result: JobPrune) -> None:
    before = result.before.astimezone().strftime("%Y-%m-%d %H:%M")
    if not result.removed:
        _plain(f"Nothing to prune: no finished task started before {before}.")
        return
    count = len(result.removed)
    _plain(
        f"Removed {count} finished task{'' if count == 1 else 's'} started before {before}: "
        + ", ".join(result.removed)
    )
