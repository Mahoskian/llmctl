"""Configuration: which llama-server to run and which models it can serve.

Lives in one TOML file so adding a model never means touching code. The file is
written with working defaults the first time it is needed.
"""

from __future__ import annotations

import os
import shutil
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import tomlkit
from pydantic import BaseModel, Field, ValidationError
from tomlkit.container import Container
from tomlkit.exceptions import TOMLKitError
from tomlkit.items import AoT, Comment, InlineTable, Item, Key, Null, Table, Whitespace

from .errors import ErrorCode, LlmctlError

DEFAULT_CONFIG = """\
# llmctl configuration. Paths may use ~.

# The llama-server binary: a path, or a name to look up on PATH.
# The LLMCTL_SERVER environment variable overrides it.
server = "llama-server"
host = "127.0.0.1"
port = 8080

# Name of the tmux session the server runs in.
session = "llmctl"

# VRAM (MiB) llama-server leaves free when it decides how much of a model goes
# on the GPU. Too little and a long prompt can crash the server mid-run.
headroom = 1024

# Models: add them with `llmctl model add` or `llmctl model scan --add`, or by
# hand:
#
# [models.mymodel]
# file = "~/models/MyModel-Q6_K.gguf"
# mmproj = "~/models/mmproj-MyModel.gguf"   # optional, for vision
# ctx = 65536
# parallel = 2                               # requests served at once; each gets ctx / 2
# args = ["--temp", "1.0"]                   # extra llama-server flags
"""


class Model(BaseModel):
    file: Path
    mmproj: Path | None = None
    ctx: int = 65536
    # Slots: requests served at once. llama-server splits the context between them.
    parallel: int = 1
    args: list[str] = Field(default_factory=list)


class Harness(BaseModel):
    """An agent harness: how to open it, and how to hand it one task.

    Placeholders are filled in at launch: `{url}`, `{model}` and `{key}`
    everywhere; `{approval}`, `{session}` and `{worktree}` in the headless parts.
    """

    # Opens it interactively.
    command: list[str]
    # Added to `command` for a headless run (one prompt in, an answer out). None
    # means the harness cannot be driven that way. The prompt goes last.
    ask: list[str] | None = None
    # Added to a headless run to name a new conversation, or continue one.
    new_session: list[str] = Field(default_factory=list)
    resume: list[str] = Field(default_factory=list)
    # Added to make the harness work in its own git worktree.
    worktree: list[str] = Field(default_factory=list)
    # Values `{approval}` may take: how much it may do without asking.
    approvals: list[str] = Field(default_factory=list)
    # How its headless output is read: "stream-json" (one JSON event per line, as
    # Qwen Code prints) or "text" (the whole output is the answer). Any other
    # value is read as text, so a typo still yields an answer.
    output: str = "stream-json"


# Known harnesses, usable without any config. A [harnesses.<name>] table in the
# config file overrides one of these or adds another.
BUILTIN_HARNESSES: dict[str, Harness] = {
    "qwen": Harness(
        command=[
            "qwen",
            "--auth-type",
            "openai",
            "--openai-base-url",
            "{url}",
            "--openai-api-key",
            "{key}",
            "--model",
            "{model}",
        ],  # fmt: skip
        ask=["--output-format", "stream-json", "--approval-mode", "{approval}"],
        new_session=["--session-id", "{session}"],
        resume=["--resume", "{session}"],
        worktree=["--worktree", "{worktree}"],
        approvals=["plan", "default", "auto-edit", "yolo"],
    ),
    "aider": Harness(
        command=[
            "aider",
            "--model",
            "openai/{model}",
            "--openai-api-base",
            "{url}",
            "--openai-api-key",
            "{key}",
        ],  # fmt: skip
    ),
}


class Config(BaseModel):
    server: Path
    host: str = "127.0.0.1"
    port: int = 8080
    headroom: int = 1024
    session: str = "llmctl"
    # What `start` with no model runs: "router" serves every model from one llama-server,
    # which loads each on demand. With "single" a model must be named.
    mode: Literal["single", "router"] = "single"
    models: dict[str, Model] = Field(default_factory=dict)
    harnesses: dict[str, Harness] = Field(default_factory=dict)


def config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(base).expanduser() / "llmctl" / "config.toml"


def state_dir() -> Path:
    """Where the log and the record of the running server live."""
    base = os.environ.get("XDG_STATE_HOME") or "~/.local/state"
    return Path(base).expanduser() / "llmctl"


def parse_raw(text: str) -> Config:
    """The config exactly as the file states it, with no built-ins merged in."""
    try:
        cfg = Config.model_validate(tomllib.loads(text))
    except (tomllib.TOMLDecodeError, ValidationError) as exc:
        raise LlmctlError(f"bad config file: {exc}", code=ErrorCode.BAD_CONFIG) from exc
    for name, model in cfg.models.items():
        if model.parallel < 1:
            raise LlmctlError(
                f"bad config file: model '{name}' has parallel = {model.parallel}; "
                "it must be 1 or more",
                code=ErrorCode.BAD_CONFIG,
            )
    return cfg


def resolve_server(server: Path) -> Path:
    """Where llama-server is: $LLMCTL_SERVER if set, else the configured value.
    A bare name is looked up on PATH (and kept as is when not found there)."""
    server = Path(os.environ.get("LLMCTL_SERVER") or server).expanduser()
    if len(server.parts) == 1:
        return Path(shutil.which(server.name) or server)
    return server


def parse(text: str) -> Config:
    cfg = parse_raw(text)
    cfg.server = resolve_server(cfg.server)
    for model in cfg.models.values():
        model.file = model.file.expanduser()
        if model.mmproj is not None:
            model.mmproj = model.mmproj.expanduser()
    builtins = {name: harness.model_copy(deep=True) for name, harness in BUILTIN_HARNESSES.items()}
    cfg.harnesses = {**builtins, **cfg.harnesses}
    return cfg


def load(path: Path | None = None) -> Config:
    """Read the config, creating it with defaults if it does not exist yet."""
    path = path or config_path()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(DEFAULT_CONFIG)
    return parse(read(path))


def mode() -> str:
    """The mode the config file states, read without writing a config that does not exist
    yet, and without checking the rest of the file, nor the mode itself."""
    path = config_path()
    if not path.exists():
        return "single"
    try:
        return str(tomllib.loads(read(path)).get("mode", "single"))
    except tomllib.TOMLDecodeError as exc:
        raise LlmctlError(f"bad config file: {exc}", code=ErrorCode.BAD_CONFIG) from exc


def read(path: Path | None = None) -> str:
    """The config file's text; one it cannot read is a bad config, not a crash."""
    path = path or config_path()
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise LlmctlError(f"bad config file: {exc}", code=ErrorCode.BAD_CONFIG) from exc


def edit(change: Callable[[tomlkit.TOMLDocument], None]) -> Path:
    """Apply `change` to the config file and write it back; returns the file's path.

    tomlkit keeps the comments and layout the change does not touch. The result
    must still load, or the file is left as it was.
    """
    path = config_path()
    text = read(path)
    try:
        # One final newline: without it a table added at the end would butt onto the last
        # line, and blank lines after it would sit between the file and the new table.
        document = tomlkit.parse(text.rstrip("\n") + "\n")
        change(document)
    except TOMLKitError as exc:
        raise LlmctlError(f"bad config file: {exc}", code=ErrorCode.BAD_CONFIG) from exc
    # Removing the last table leaves the blank line that led into it.
    text = tomlkit.dumps(document).rstrip("\n") + "\n"
    parse(text)
    try:
        # Encoded before the file is opened: opening it for writing empties it.
        data = text.encode("utf-8")
    except UnicodeEncodeError as exc:  # the file was UTF-8, so the change brought it
        raise LlmctlError(
            f"cannot put that in the config file, which is UTF-8: {exc}",
            code=ErrorCode.INVALID_ARGUMENT,
        ) from exc
    path.write_bytes(data)
    return path


def add_table(
    document: tomlkit.TOMLDocument, table: str, name: str, values: dict[str, Any]
) -> None:
    """Add `values` as [<table>.<name>] at the end of the file.

    If the file holds `<table>` as an inline table, the entry joins it in kind,
    since no [<table>.<name>] header may follow an inline table.
    """
    parent = document.get(table)
    if isinstance(parent, InlineTable):
        entry = tomlkit.inline_table()
        entry.update(values)
        parent[name] = entry
        return
    entry = tomlkit.table()
    entry.update(values)
    # A super table renders as a lone [<table>.<name>] header, which TOML allows
    # after the file's other [<table>.*] tables, wherever those are.
    wrapper = tomlkit.table(is_super_table=True)
    wrapper.append(name, entry)
    document.append(table, wrapper)


def remove_table(document: tomlkit.TOMLDocument, table: str, name: str) -> None:
    """Remove the <table>.<name> entry, however the file spells it.

    A comment block directly above a header belongs to that header's table: it goes
    with the table, and the block above the next table stays. Comments a blank line
    sets apart from the removed table's keys sit between tables, so they stay too.
    """
    path = _header_path(document, table, name)
    if path is None:  # inline tables and dotted keys have no header to sit between
        _delete(document, table, name)
        return
    entry = path[-1][0].body[path[-1][1]][1]
    assert isinstance(entry, Table)

    # tomlkit keeps the lines above a header at the end of whatever renders before it.
    target, at = _rendered_before(path)
    end = len(target.body) if at is None else at
    start = end
    while start > 0 and isinstance(target.body[start - 1][1], Comment | Null):
        start -= 1
    for index in range(start, end):
        target.body[index] = (None, Null())

    last = _rendered_last(entry.value)
    trailing: list[Item] = []
    for _, item in reversed(last.body):
        if not isinstance(item, Comment | Whitespace | Null):
            break
        if not isinstance(item, Null):
            trailing.insert(0, item)
    blanks = [i for i, item in enumerate(trailing) if _is_blank(item)]
    if blanks:
        kept = trailing[blanks[0] + 1 :]
    elif last is not _rendered_last(document):  # comments directly above the next header
        kept = trailing
    else:  # comments run on from the last table's keys at the end of the file: its own
        kept = []

    _delete(document, table, name)
    # tomlkit indexes keys by their place in the body, so an insert moves the later ones.
    if at is not None:
        for key, index in target._map.items():
            if isinstance(index, tuple):
                target._map[key] = tuple(i + len(kept) if i >= at else i for i in index)
            elif index >= at:
                target._map[key] = index + len(kept)
    target.body[end:end] = [(None, item) for item in kept]


def _delete(document: tomlkit.TOMLDocument, table: str, name: str) -> None:
    """Delete <table>.<name>, keeping a [<table>] header the file writes out.

    Deleting through tomlkit's view of a <table> split around other tables drops a part
    it leaves empty, and with it the header and the comments that part holds. So the
    entry goes from each part that holds a piece of it (a sub-table can sit in another).
    """
    parts = [
        item
        for key, item in document.body
        if key is not None
        and not key.is_dotted()
        and key.key == table
        and isinstance(item, Table)
        and name in item
    ]
    for part in parts:
        del part[name]
    if not parts:
        del document[table][name]


def _header_path(
    document: tomlkit.TOMLDocument, table: str, name: str
) -> list[tuple[Container, int]] | None:
    """Where the [<table>.<name>] table sits: (container, index) from the root down.

    None when the entry is not a table under a header of its own.
    """
    for index, (key, item) in enumerate(document.body):
        if key is None or key.is_dotted() or key.key != table or not isinstance(item, Table):
            continue
        for sub_index, (sub_key, sub_item) in enumerate(item.value.body):
            if sub_key is not None and sub_key.key == name:
                if sub_key.is_dotted() or not isinstance(sub_item, Table):
                    return None
                return [(document, index), (item.value, sub_index)]
    return None


def _rendered_before(path: list[tuple[Container, int]]) -> tuple[Container, int | None]:
    """The container that renders right before the entry at the end of `path`, and the
    index there to insert at (None: its end)."""
    for depth in reversed(range(len(path))):
        container, index = path[depth]
        previous = _last_header_table(container.body[:index])
        if previous is not None:
            return _rendered_last(previous), None
        if depth == 0:
            return container, index
        owner = path[depth - 1][0].body[path[depth - 1][1]][1]
        # A super table cannot hold comments: it would print a header of its own.
        if isinstance(owner, Table) and not owner.is_super_table():
            return container, index
    raise AssertionError("the root always holds comments")


def _last_header_table(body: list[tuple[Key | None, Item]]) -> Container | None:
    """The last item of `body`, if it is a table under a header of its own, as a container."""
    for key, item in reversed(body):
        if isinstance(item, Null):
            continue
        if isinstance(item, AoT) and item.body:
            return item.body[-1].value
        if isinstance(item, Table) and key is not None and not key.is_dotted():
            return item.value
        return None
    return None


def _rendered_last(container: Container) -> Container:
    """The container whose items render last among `container` and the tables in it."""
    while (inner := _last_header_table(container.body)) is not None:
        container = inner
    return container


def _is_blank(item: Item) -> bool:
    return isinstance(item, Whitespace) and "\n" in item.as_string()
