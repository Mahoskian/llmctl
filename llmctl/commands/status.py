"""`llmctl status` -- is a server up, and what has it loaded."""

from __future__ import annotations

import typer

from ..core import config
from ..core.controller import Controller
from ..core.models import ServerStatus
from ..core.schema import results
from ..ui import views
from ..ui.console import emit, json_option


def run(*, host: str | None = None, port: int | None = None) -> ServerStatus:
    return Controller(config.load()).status(host=host, port=port)


@results(ServerStatus)
def command(
    port: int | None = typer.Option(None, "--port", "-p"),
    host: str | None = typer.Option(None, "--host"),
    as_json: bool = json_option(),
) -> None:
    """Show whether a server is running and what it holds."""
    result = run(host=host, port=port)
    emit(result, as_json, views.show_status)
    if result.state == "stopped":
        raise typer.Exit(1)
