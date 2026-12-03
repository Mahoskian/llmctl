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

console = Console()
err = Console(stderr=True)


def json_option(help: str = "Machine-readable output.") -> Any:
    """The `--json` option of every command, defined once so they all behave alike."""
    return typer.Option(False, "--json", help=help)


def emit[T: BaseModel](result: T, as_json: bool, render: Callable[[T], None]) -> None:
    """Print a command's result: raw JSON if asked, otherwise `render` it."""
    if as_json:
        # Plain write, not rich: no wrapping or colour codes in machine output.
        sys.stdout.write(result.model_dump_json(indent=2) + "\n")
    else:
        render(result)


def fail(error: LlmctlError) -> NoReturn:
    """Print `error` as one line on stderr and exit with its code's exit code."""
    line = error.message if error.hint is None else f"{error.message}; {error.hint}"
    # Escaped, and no emoji: messages hold config headers like [models.x] and user input
    # like :fire:, which rich would turn into markup and emoji.
    err.print(f"[red]error:[/red] {escape(line)}", highlight=False, emoji=False)
    raise SystemExit(error.code.exit_code)
