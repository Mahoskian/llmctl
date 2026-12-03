"""Agent harnesses: the registry in the config, and their tmux sessions."""

from __future__ import annotations

import json
import os
import re
import shutil

from . import config
from .errors import ErrorCode
from .library import drop_block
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


def open_session(name: str, command: list[str], settings: HarnessEnv) -> HarnessSession:
    """Open `command` in the harness's tmux session, or find it already open."""
    cfg = config.load()
    session = session_for(cfg, name)
    cwd = os.getcwd()
    if session.exists():
        return HarnessSession(
            name=name, session=session.name, command=command, cwd=cwd, created=False
        )
    if shutil.which(command[0]) is None:
        raise LlmctlError(f"command not found: {command[0]}", code=ErrorCode.COMMAND_NOT_FOUND)
    try:
        session.create_interactive(command, cwd=cwd, env=settings.variables)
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
    path = config.config_path()
    block = f"\n[harnesses.{name}]\ncommand = {json.dumps(command)}\n"
    path.write_text(path.read_text().rstrip("\n") + "\n" + block)
    config.load()  # fail loudly now if what was written does not parse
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
    path = config.config_path()
    path.write_text(drop_block(path.read_text(), "harnesses", name))
    if name in defined_in_file():
        raise LlmctlError(
            f"could not find the [harnesses.{name}] block in {path}",
            code=ErrorCode.BAD_CONFIG,
            hint="edit it by hand",
        )
    return HarnessChange(names=[name], config_path=path)


def prune() -> HarnessChange:
    """Remove config-defined harnesses whose program is not installed."""
    # listing() loads the config first, so a first run creates it rather than failing to read it.
    gone = [h.name for h in listing().harnesses if not h.builtin and not h.installed]
    for name in gone:
        remove(name)
    return HarnessChange(names=gone, config_path=config.config_path())
