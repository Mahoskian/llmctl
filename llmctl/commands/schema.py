"""`llmctl schema` -- the machine interface: every command's --json output, as JSON schema."""

from __future__ import annotations

import typer

from ..core import schema
from ..core.models import SchemaDocument
from ..core.schema import results
from ..ui import views
from ..ui.console import emit, json_option


def run() -> SchemaDocument:
    """The shape of every command's `--json` result and of the error document, and the
    exit codes."""
    # Imported here: cli builds the command tree and imports this module to do it.
    from ..cli import app

    return schema.build(typer.main.get_command(app))


@results(SchemaDocument)
def command(
    as_json: bool = json_option(),
) -> None:
    """Print the JSON schema of every command's --json output."""
    emit(run(), as_json, views.show_schema)
