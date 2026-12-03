"""`llmctl restart` -- stop, then start again with the same settings."""

from __future__ import annotations

import typer

from ..core import config
from ..core.controller import START_TIMEOUT, Controller
from ..core.errors import ErrorCode
from ..core.models import LlmctlError, StartResult
from ..core.schema import results
from ..ui import views
from ..ui.console import emit, json_option


def run(*, wait: bool = True, timeout: float = START_TIMEOUT) -> StartResult:
    controller = Controller(config.load())
    record = controller.record()
    if record is None:
        raise LlmctlError(
            "nothing to restart: no server was started with 'llmctl start'",
            code=ErrorCode.NOT_RUNNING,
        )
    controller.stop()
    return controller.start(record.plan, wait=wait, timeout=timeout)


@results(StartResult)
def command(
    wait: bool = typer.Option(True, "--wait/--no-wait", help="Wait until the model has loaded."),
    timeout: float = typer.Option(START_TIMEOUT, "--timeout", help="Seconds to wait for loading."),
    as_json: bool = json_option(),
) -> None:
    """Restart the server with the settings it was started with."""
    result = run(wait=wait, timeout=timeout)
    emit(result, as_json, views.show_start)
    if result.state == "failed":
        raise typer.Exit(1)
