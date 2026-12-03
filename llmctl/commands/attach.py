"""`llmctl attach` -- watch the server live in its tmux session."""

from __future__ import annotations

from ..core import config
from ..core.controller import Controller
from ..core.errors import ErrorCode
from ..core.models import LlmctlError


def run() -> None:
    """Hand the terminal to the tmux session. Does not return on success."""
    controller = Controller(config.load())
    if not controller.session.exists():
        raise LlmctlError(
            "no server is running",
            code=ErrorCode.NOT_RUNNING,
            hint="'llmctl logs' shows the last run's output",
        )
    controller.session.attach()


def command() -> None:
    """Watch the server live in its tmux session.

    Detach with Ctrl-b d; the server keeps running.
    """
    run()
