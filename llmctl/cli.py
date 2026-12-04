"""The `llmctl` command line.

Layout, the same for every command:

- `commands/<name>.py` has a function per verb, which does the work and
  returns a pydantic model, and a thin typer wrapper around each. A flat verb's
  function is `run()`; a group's are named for its sub-verbs (`model.add()`).
- `core/` holds the logic and the result models; it never prints.
- `ui/` turns a result model into output for a person.

So anything the command line can do, code can do by calling `run()` directly,
and `--json` on any command prints the same model for a machine.
"""

from __future__ import annotations

import typer
from typer.core import TyperGroup

from . import __version__
from .commands import attach, bench, harness, logs, model, restart, schema, start, status, stop
from .core.errors import LlmctlError
from .ui import console, helptree
from .ui.console import fail


class TreeGroup(TyperGroup):
    """The root command, with help drawn as a verb / sub-verb tree."""

    def format_help(self, ctx, formatter) -> None:
        helptree.show(self, ctx)


app = typer.Typer(
    cls=TreeGroup,
    no_args_is_help=True,
    help="Launch and inspect local llama.cpp model servers.",
)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"llmctl {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    version: bool = typer.Option(
        False,
        "--version",
        help="Show the version and exit.",
        callback=_show_version,
        is_eager=True,
    ),
) -> None:
    """Options that come before the verb."""


# The server's lifecycle stays flat: these are typed constantly.
app.command("start", cls=start.StartCommand)(start.command)
app.command("stop")(stop.command)
app.command("restart")(restart.command)
app.command("status")(status.command)
app.command("attach")(attach.command)
app.command("logs")(logs.command)
app.command("schema")(schema.command)

# Everything else is grouped by concept. A group run bare prints its help.
app.add_typer(model.app, name="model")
app.add_typer(bench.app, name="bench")
app.add_typer(harness.app, name="harness")


def main() -> None:
    # The options set these on every parse; cleared first for a failure raised before the
    # options are parsed, which would otherwise read an earlier in-process run's value.
    console.json_requested = console.stream_requested = False
    try:
        app()
    except LlmctlError as exc:
        fail(exc, as_json=console.json_requested)
