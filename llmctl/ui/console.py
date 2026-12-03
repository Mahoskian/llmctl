"""Shared output plumbing: the consoles, and the one place that decides between
JSON for machines and pretty printing for people."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import NoReturn

from pydantic import BaseModel
from rich.console import Console

console = Console()
err = Console(stderr=True)


def emit[T: BaseModel](result: T, as_json: bool, render: Callable[[T], None]) -> None:
    """Print a command's result: raw JSON if asked, otherwise `render` it."""
    if as_json:
        # Plain write, not rich: no wrapping or colour codes in machine output.
        sys.stdout.write(result.model_dump_json(indent=2) + "\n")
    else:
        render(result)


def fail(message: str) -> NoReturn:
    err.print(f"[red]error:[/red] {message}", highlight=False)
    raise SystemExit(1)
