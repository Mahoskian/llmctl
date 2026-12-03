"""`llmctl logs` -- the server's log, which survives a crash."""

from __future__ import annotations

import os

import typer

from ..core import config
from ..core.controller import Controller
from ..core.errors import ErrorCode
from ..core.models import LlmctlError, LogTail
from ..core.schema import results
from ..ui import views
from ..ui.console import emit, json_option


def run(*, lines: int = 50) -> LogTail:
    return Controller(config.load()).logs(lines)


def follow(*, lines: int = 50) -> None:
    """Stream the log as it grows. Does not return on success."""
    path = Controller(config.load()).log_path
    if not path.exists():
        raise LlmctlError(f"no log yet: {path}", code=ErrorCode.FILE_NOT_FOUND)
    os.execvp("tail", ["tail", "-n", str(lines), "-F", str(path)])


@results(LogTail)
def command(
    lines: int = typer.Option(50, "--lines", "-n", help="How many lines from the end."),
    follow_log: bool = typer.Option(False, "--follow", "-f", help="Keep printing new lines."),
    as_json: bool = json_option(),
) -> None:
    """Show the end of the server log."""
    if follow_log:
        follow(lines=lines)
    emit(run(lines=lines), as_json, views.show_logs)
