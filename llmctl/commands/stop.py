"""`llmctl stop` -- stop the server and close its tmux session."""

from __future__ import annotations

import typer

from ..core import config
from ..core.controller import STOP_TIMEOUT, Controller
from ..core.models import StopResult
from ..ui import views
from ..ui.console import emit


def run(*, timeout: float = STOP_TIMEOUT) -> StopResult:
    return Controller(config.load()).stop(timeout=timeout)


def command(
    timeout: float = typer.Option(STOP_TIMEOUT, "--timeout", help="Seconds before forcing it."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Stop the server."""
    emit(run(timeout=timeout), as_json, views.show_stop)
