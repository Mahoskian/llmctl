"""Shared output plumbing: the consoles, and the one place that decides between
JSON for machines and pretty printing for people."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any, NoReturn

import typer
from pydantic import BaseModel
from rich.console import Console
from rich.markup import escape

from ..core.errors import LlmctlError
from ..core.models import ErrorDocument

console = Console()
err = Console(stderr=True)

# Whether the command being run was given --json. Its failure reaches `fail()` after the
# command has returned, so the option notes it here as it is parsed.
json_requested = False
# Whether it was given an option that makes it print a stream of JSON lines; a failure
# then ends the stream with the error document on one line, --json or not.
stream_requested = False


def _note_json(value: bool) -> bool:
    global json_requested
    json_requested = value
    return value


def _note_stream(value: bool) -> bool:
    global stream_requested
    stream_requested = value
    return value


def json_option(help: str = "Machine-readable output.") -> Any:
    """The `--json` option of every command, defined once so they all behave alike."""
    return typer.Option(False, "--json", help=help, callback=_note_json)


def stream_option(*names: str, help: str) -> Any:
    """An option that makes a command print a stream of JSON lines (see `emit_line`)."""
    return typer.Option(False, *names, help=help, callback=_note_stream)


def emit[T: BaseModel](result: T, as_json: bool, render: Callable[[T], None]) -> None:
    """Print a command's result: raw JSON if asked, otherwise `render` it."""
    if as_json:
        # Plain write, not rich: no wrapping or colour codes in machine output.
        sys.stdout.write(result.model_dump_json(indent=2) + "\n")
    else:
        render(result)


def emit_line(line: BaseModel) -> None:
    """Print one line of a stream: a JSON document on one line, flushed at once so a
    program reading the pipe has it while the command still runs."""
    sys.stdout.write(line.model_dump_json() + "\n")
    sys.stdout.flush()


def fail(error: LlmctlError, as_json: bool = False) -> NoReturn:
    """Print `error` as one line on stderr and exit with its code's exit code.

    With `as_json` it is also printed as an error document on stdout, where the
    command's result would have been, so stdout still holds one JSON document. In
    a stream of JSON lines it is always printed, on one line, as the last of them.
    """
    if as_json or stream_requested:
        document = ErrorDocument.of(error).model_dump_json(indent=None if stream_requested else 2)
        sys.stdout.write(document + "\n")
    line = error.message if error.hint is None else f"{error.message}; {error.hint}"
    # Escaped, and no emoji: messages hold config headers like [models.x] and user input
    # like :fire:, which rich would turn into markup and emoji.
    err.print(f"[red]error:[/red] {escape(line)}", highlight=False, emoji=False)
    raise SystemExit(error.code.exit_code)
