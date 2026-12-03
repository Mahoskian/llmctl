"""`llmctl status` -- is a server up, and what has it loaded."""

from __future__ import annotations

import typer

from ..core import config
from ..core.controller import Controller
from ..core.models import ServerStatus
from ..ui import views
from ..ui.console import emit


def run(*, host: str | None = None, port: int | None = None) -> ServerStatus:
    return Controller(config.load()).status(host=host, port=port)


def command(
    port: int | None = typer.Option(None, "--port", "-p"),
    host: str | None = typer.Option(None, "--host"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Show whether a server is running and what it holds."""
    result = run(host=host, port=port)
    emit(result, as_json, views.show_status)
    if result.state == "stopped":
        raise typer.Exit(1)
