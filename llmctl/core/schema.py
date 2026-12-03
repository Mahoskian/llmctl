"""The machine interface as data: what each command prints under `--json`.

A command declares the models its `--json` can print with `@results(...)` on its
typer wrapper, and an option that makes it print a stream of JSON lines instead,
with the models of those lines, with `@streams(...)`. `build()` walks the command
tree, so a command added later is in the document as soon as it is registered, with
no list here to keep up to date.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import reduce
from operator import or_
from typing import Any

from pydantic import BaseModel, TypeAdapter
from pydantic.json_schema import GenerateJsonSchema

from .. import __version__
from .errors import ErrorCode, ExitCode
from .models import ErrorDocument, ExitCodeInfo, SchemaDocument, StreamSchema

_RESULTS = "__llmctl_results__"
_STREAMS = "__llmctl_streams__"


def results[F: Callable[..., Any]](*models: type[BaseModel]) -> Callable[[F], F]:
    """Declare the models a command's `--json` prints; more than one if it varies by option."""

    def declare(command: F) -> F:
        setattr(command, _RESULTS, models)
        return command

    return declare


def streams[F: Callable[..., Any]](option: Any, *models: type[BaseModel]) -> Callable[[F], F]:
    """Declare that `option` makes a command print one JSON document per line, of `models`.

    `option` is the typer option itself, the default of the command's parameter, so its
    name is written once, where the option is made, and read from there.
    """
    name = next(decl for decl in option.param_decls if decl.startswith("--"))

    def declare(command: F) -> F:
        setattr(command, _STREAMS, (name, models))
        return command

    return declare


def streamed(command: Any) -> tuple[str, tuple[type[BaseModel], ...]] | None:
    """The streaming option a click command's callback declares, with its line models."""
    return getattr(command.callback, _STREAMS, None)


def declared(command: Any) -> tuple[type[BaseModel], ...] | None:
    """The result models a click command's callback declares, if any."""
    # typer wraps the callback with functools.update_wrapper, which copies the attribute.
    return getattr(command.callback, _RESULTS, None)


def commands(group: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Every command under `group` with its path ("model list"), in registration order.

    A group is listed itself only when its own callback declares results: one that
    does something when run bare, such as list.
    """
    for name, command in group.commands.items():
        path = f"{prefix}{name}"
        children = getattr(command, "commands", None)
        if children is None or declared(command):
            yield path, command
        if children is not None:
            yield from commands(command, f"{path} ")


class _Printed(GenerateJsonSchema):
    """The schema of what `model_dump_json` writes: every field, defaults included."""

    def field_is_required(self, field: Any, total: bool) -> bool:
        # As pydantic's json_schema_serialization_defaults_required does, for every model
        # without setting it on each: a field with a default is still always printed.
        return field.get("serialization_exclude_if") is None


def json_schema(models: tuple[type[BaseModel], ...]) -> dict[str, Any]:
    schema = TypeAdapter(reduce(or_, models)).json_schema(
        mode="serialization", schema_generator=_Printed
    )
    # Named on each schema, not on the document, which is itself no schema: a reader that
    # takes one command's schema out still knows the draft it follows.
    return {"$schema": _Printed.schema_dialect, **schema}


def build(root: Any) -> SchemaDocument:
    """The document for the click command tree under `root`."""
    return SchemaDocument(
        version=__version__,
        commands={
            path: json_schema(models) if (models := declared(command)) else None
            for path, command in commands(root)
        },
        streams={
            path: StreamSchema(option=stream[0], line=json_schema(stream[1]))
            for path, command in commands(root)
            if (stream := streamed(command))
        },
        error=json_schema((ErrorDocument,)),
        error_codes={code.value: int(code.exit_code) for code in ErrorCode},
        exit_codes=[
            ExitCodeInfo(code=int(code), name=code.name.lower(), meaning=code.meaning)
            for code in ExitCode
        ],
    )
