"""Agent harnesses: the registry in the config, and their tmux sessions."""

from __future__ import annotations

import os
import re
import shutil

from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticSerializationError

from . import config
from .errors import ErrorCode
from .models import (
    HarnessChange,
    HarnessEnv,
    HarnessInfo,
    HarnessList,
    HarnessSession,
    HarnessStop,
    LlmctlError,
)
from .tmux import SessionExists, TmuxError, TmuxSession

PLACEHOLDERS = "{url}, {model}, {key}"


def session_for(cfg: config.Config, name: str) -> TmuxSession:
    """Each harness gets its own session, named after the server's."""
    return TmuxSession(name=f"{cfg.session}-{re.sub(r'[^A-Za-z0-9_-]+', '-', name)}")


def defined_in_file() -> set[str]:
    """Harness names the config file itself defines (as opposed to built-ins)."""
    return set(config.parse_raw(config.read()).harnesses)


def listing() -> HarnessList:
    cfg = config.load()
    in_file = defined_in_file()
    harnesses = []
    for name, harness in cfg.harnesses.items():
        session = session_for(cfg, name)
        harnesses.append(
            HarnessInfo(
                name=name,
                command=harness.command,
                installed=bool(harness.command) and shutil.which(harness.command[0]) is not None,
                builtin=name not in in_file,
                session=session.name if session.exists() else None,
            )
        )
    return HarnessList(harnesses=harnesses)


def resolve(argv: list[str], settings: HarnessEnv) -> tuple[str, list[str]]:
    """(name, command) for `argv`.

    If the first word names a configured harness: that harness's command with
    its placeholders filled in, followed by the remaining words. Otherwise
    `argv` itself, named after its program.
    """
    harness = config.load().harnesses.get(argv[0])
    if harness is None:
        return os.path.basename(argv[0]), argv
    values = {
        "url": settings.url,
        "model": settings.model,
        "key": settings.variables["OPENAI_API_KEY"],
    }
    try:
        command = [word.format(**values) for word in harness.command]
    except (KeyError, IndexError, ValueError) as exc:
        raise LlmctlError(
            f"harness '{argv[0]}' has a bad placeholder (use {PLACEHOLDERS}): {exc}",
            code=ErrorCode.BAD_CONFIG,
        ) from exc
    if not command:
        raise LlmctlError(f"harness '{argv[0]}' has an empty command", code=ErrorCode.BAD_CONFIG)
    return argv[0], command + argv[1:]


class _Opened(BaseModel):
    """What a harness's session was opened with, kept on the session itself."""

    model: str
    command: list[str] | None  # None when it was too long to keep, or not UTF-8


# The session's tag that holds it, as a JSON object: that ends in "}", never in the ";"
# at which tmux would split its command line.
_TAG = "llmctl-harness"
# tmux refuses a call of more than about 16 KiB, and the tag shares one with the session's
# folder (at most 4 KiB). JSON doubles each quote and backslash of the command, so a tag
# longer than this keeps the model alone, and a harness opens whenever its command fits.
_TAG_MAX = 8192


def _opened(session: TmuxSession) -> _Opened | None:
    """What `session` was opened with, or None if llmctl did not keep it there."""
    try:
        return _Opened.model_validate_json(session.tag(_TAG) or "")
    except ValidationError:
        return None


def open_session(
    name: str, command: list[str], settings: HarnessEnv, *, model: str | None = None
) -> HarnessSession:
    """Open `command` in the harness's tmux session, or find it already open.

    An open session is given back as it was opened, with the command its pane runs if that
    was short enough to keep. One opened for another model is refused: it keeps running
    what it runs. One llmctl kept no record of (opened by hand, or by an older llmctl) is
    given back only to a run that asked for no `model`: what it runs is unknown.
    """
    cfg = config.load()
    session = session_for(cfg, name)
    cwd = os.getcwd()
    if session.exists():
        opened = _opened(session)
        if opened is None and model is None:
            return HarnessSession(
                name=name, session=session.name, command=command, cwd=cwd, created=False
            )
        if opened is None:
            raise LlmctlError(
                f"no record of what harness '{name}' runs",
                code=ErrorCode.ALREADY_RUNNING,
                hint=f"'tmux attach -t {session.name}' or 'llmctl harness stop {name}'",
            )
        if opened.model != settings.model:
            raise LlmctlError(
                f"harness '{name}' runs model '{opened.model}'",
                code=ErrorCode.ALREADY_RUNNING,
                hint=f"'llmctl harness stop {name}' first",
            )
        kept = opened.command or command
        return HarnessSession(name=name, session=session.name, command=kept, cwd=cwd, created=False)
    if shutil.which(command[0]) is None:
        raise LlmctlError(f"command not found: {command[0]}", code=ErrorCode.COMMAND_NOT_FOUND)
    try:
        tag = _Opened(model=settings.model, command=command).model_dump_json()
    except PydanticSerializationError:  # a word that is not UTF-8, such as a file name
        tag = None
    if tag is None or len(tag.encode()) > _TAG_MAX:
        tag = _Opened(model=settings.model, command=None).model_dump_json()
    try:
        session.create_interactive(command, cwd=cwd, env=settings.variables, tags={_TAG: tag})
    except SessionExists as exc:  # another run opened it since the check above
        raise LlmctlError(
            f"harness '{name}' is already open in tmux",
            code=ErrorCode.ALREADY_RUNNING,
            hint=f"attach with 'llmctl harness run {name}'",
        ) from exc
    except TmuxError as exc:
        raise LlmctlError(str(exc), code=ErrorCode.TMUX_FAILED) from exc
    return HarnessSession(name=name, session=session.name, command=command, cwd=cwd, created=True)


def stop(name: str) -> HarnessStop:
    session = session_for(config.load(), name)
    return HarnessStop(name=name, session=session.name, was_running=session.kill())


def add(name: str, command: list[str]) -> HarnessChange:
    """Define a harness in the config file. A built-in of the same name is overridden."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise LlmctlError(
            f"invalid harness name '{name}': use letters, digits, '-' and '_'",
            code=ErrorCode.INVALID_ARGUMENT,
        )
    if not command:
        raise LlmctlError("a harness needs a command", code=ErrorCode.INVALID_ARGUMENT)
    config.load()
    if name in defined_in_file():
        raise LlmctlError(
            f"a harness named '{name}' is already in the config",
            code=ErrorCode.ALREADY_EXISTS,
            hint="remove it first",
        )
    try:
        [word.format(url="", model="", key="") for word in command]
    except (KeyError, IndexError, ValueError) as exc:
        raise LlmctlError(
            f"bad placeholder in the command (use {PLACEHOLDERS}): {exc}",
            code=ErrorCode.INVALID_ARGUMENT,
        ) from exc
    path = config.edit(
        lambda document: config.add_table(document, "harnesses", name, {"command": command})
    )
    return HarnessChange(names=[name], config_path=path)


def remove(name: str) -> HarnessChange:
    """Remove a harness from the config file."""
    cfg = config.load()
    if name not in cfg.harnesses:
        known = ", ".join(cfg.harnesses) or "none"
        raise LlmctlError(
            f"unknown harness '{name}' (known: {known})", code=ErrorCode.HARNESS_NOT_FOUND
        )
    if name not in defined_in_file():
        raise LlmctlError(
            f"'{name}' is built in and cannot be removed",
            code=ErrorCode.UNSUPPORTED,
            hint="'add' can override it",
        )
    path = config.edit(lambda document: config.remove_table(document, "harnesses", name))
    return HarnessChange(names=[name], config_path=path)


def prune() -> HarnessChange:
    """Remove config-defined harnesses whose program is not installed."""
    # listing() loads the config first, so a first run creates it rather than failing to read it.
    gone = [h.name for h in listing().harnesses if not h.builtin and not h.installed]
    for name in gone:
        remove(name)
    return HarnessChange(names=gone, config_path=config.config_path())
