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

import tomllib

import pydantic
import typer
from typer.core import TyperGroup

from .commands import attach, bench, harness, logs, model, restart, start, status, stop
from .core.errors import ErrorCode, LlmctlError
from .ui import helptree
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

# The server's lifecycle stays flat: these are typed constantly.
app.command("start", no_args_is_help=True)(start.command)
app.command("stop")(stop.command)
app.command("restart")(restart.command)
app.command("status")(status.command)
app.command("attach")(attach.command)
app.command("logs")(logs.command)

# Everything else is grouped by concept. A group run bare prints its help.
app.add_typer(model.app, name="model")
app.add_typer(bench.app, name="bench")
app.add_typer(harness.app, name="harness")


def main() -> None:
    try:
        app()
    except LlmctlError as exc:
        fail(exc)
    except (tomllib.TOMLDecodeError, pydantic.ValidationError) as exc:
        # config.parse_raw already raises these as a coded error; this catches any other path.
        fail(LlmctlError(f"bad config file: {exc}", code=ErrorCode.BAD_CONFIG))
