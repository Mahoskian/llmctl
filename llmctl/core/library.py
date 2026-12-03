"""Registering model files in the config: one at a time, or by scanning a folder."""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import config
from .controller import Controller
from .errors import ErrorCode
from .models import (
    AddResult,
    LlmctlError,
    PruneResult,
    RemoveResult,
    ScanEntry,
    ScanResult,
)

DEFAULT_SCAN_DIR = Path("~/.lmstudio/models")
DEFAULT_CTX = 65536


def slug(file: Path) -> str:
    """A short name for a model file: lowercase, dashes, no extension."""
    return re.sub(r"[^a-z0-9]+", "-", file.stem.lower()).strip("-")


def is_mmproj(file: Path) -> bool:
    return file.name.lower().startswith("mmproj")


def find_mmproj(file: Path) -> Path | None:
    """The vision component that ships alongside `file`, if there is exactly one."""
    matches = sorted(p for p in file.parent.glob("*.gguf") if is_mmproj(p))
    return matches[0] if len(matches) == 1 else None


def add(
    file: Path,
    *,
    name: str | None = None,
    ctx: int = DEFAULT_CTX,
    mmproj: Path | None = None,
    args: list[str] | None = None,
) -> AddResult:
    """Append a model to the config file, leaving the rest of it untouched."""
    file = file.expanduser().resolve()
    if not file.is_file():
        raise LlmctlError(f"model file not found: {file}", code=ErrorCode.FILE_NOT_FOUND)
    if is_mmproj(file):
        raise LlmctlError(
            f"{file.name} is a vision component, not a model", code=ErrorCode.INVALID_ARGUMENT
        )
    cfg = config.load()
    name = name or slug(file)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise LlmctlError(
            f"invalid model name '{name}': use letters, digits, '-', '_' and '.'",
            code=ErrorCode.INVALID_ARGUMENT,
        )
    if name in cfg.models:
        raise LlmctlError(
            f"a model named '{name}' is already configured",
            code=ErrorCode.ALREADY_EXISTS,
            hint="pick another name with --name",
        )
    for existing_name, existing in cfg.models.items():
        if existing.file.resolve() == file:
            raise LlmctlError(
                f"that file is already configured as '{existing_name}'",
                code=ErrorCode.ALREADY_EXISTS,
            )
    mmproj = mmproj.expanduser().resolve() if mmproj else find_mmproj(file)

    # json.dumps gives valid TOML basic strings and arrays of strings.
    lines = [f"\n[models.{json.dumps(name)}]", f"file = {json.dumps(str(file))}"]
    if mmproj is not None:
        lines.append(f"mmproj = {json.dumps(str(mmproj))}")
    lines.append(f"ctx = {ctx}")
    if args:
        lines.append(f"args = {json.dumps(args)}")
    path = config.config_path()
    text = path.read_text()
    path.write_text(text.rstrip("\n") + "\n" + "\n".join(lines) + "\n")
    config.load()  # fail loudly now if what was written does not parse
    return AddResult(name=name, file=file, ctx=ctx, mmproj=mmproj, config_path=path)


def scan(directory: Path | None = None, *, add_new: bool = False) -> ScanResult:
    """Find model files under `directory`; with `add_new`, register the new ones."""
    directory = (directory or DEFAULT_SCAN_DIR).expanduser()
    if not directory.exists():
        raise LlmctlError(f"not a directory: {directory}", code=ErrorCode.FILE_NOT_FOUND)
    if not directory.is_dir():
        raise LlmctlError(f"not a directory: {directory}", code=ErrorCode.INVALID_ARGUMENT)
    configured = {m.file.resolve(): name for name, m in config.load().models.items()}
    entries = []
    for file in sorted(directory.rglob("*.gguf")):
        if is_mmproj(file):
            continue
        known_as = configured.get(file.resolve())
        entry = ScanEntry(
            file=file,
            size_bytes=file.stat().st_size,
            name=known_as or slug(file),  # the configured name, or the one --add would give
            mmproj=find_mmproj(file),
            configured=known_as is not None,
        )
        if add_new and not entry.configured:
            entry.name = add(file).name
            entry.added = True
        entries.append(entry)
    return ScanResult(directory=directory, entries=entries)


def drop_block(text: str, table: str, name: str) -> str:
    """`text` without the [<table>.<name>] table: its header up to the next header."""
    headers = {f"[{table}.{name}]", f"[{table}.{json.dumps(name)}]"}
    kept: list[str] = []
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            inside = stripped in headers
        if not inside:
            kept.append(line)
    # Removing a block can leave a run of blank lines behind; collapse it.
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(kept))
    return result.rstrip("\n") + "\n"


def remove(name: str, *, delete_files: bool = False) -> RemoveResult:
    """Forget a model. With `delete_files`, also delete its file from disk.

    The vision component is deleted too, unless another configured model still
    uses it. A model that is currently being served is never removed.
    """
    cfg = config.load()
    model = cfg.models.get(name)
    if model is None:
        known = ", ".join(cfg.models) or "none"
        raise LlmctlError(
            f"unknown model '{name}' (known: {known})", code=ErrorCode.MODEL_NOT_FOUND
        )
    controller = Controller(cfg)
    record = controller.record() if controller.session.exists() else None
    if record is not None and record.plan.model == name:
        raise LlmctlError(
            f"'{name}' is running",
            code=ErrorCode.MODEL_RUNNING,
            hint="stop it first with 'llmctl stop'",
        )

    path = config.config_path()
    path.write_text(drop_block(path.read_text(), "models", name))
    remaining = config.load().models
    if name in remaining:
        raise LlmctlError(
            f"could not find the [models.{name}] block in {path}",
            code=ErrorCode.BAD_CONFIG,
            hint="edit it by hand",
        )

    result = RemoveResult(name=name, file=model.file, config_path=path)
    if delete_files:
        targets = [model.file]
        still_used = {m.mmproj.resolve() for m in remaining.values() if m.mmproj}
        still_used |= {m.file.resolve() for m in remaining.values()}
        if model.mmproj is not None:
            targets.append(model.mmproj)
        for target in targets:
            if target.resolve() in still_used or not target.is_file():
                continue
            result.freed_bytes += target.stat().st_size
            target.unlink()
            result.deleted.append(target)
    return result


def prune() -> PruneResult:
    """Forget every model whose file is gone from disk."""
    cfg = config.load()
    missing = [name for name, model in cfg.models.items() if not model.file.exists()]
    for name in missing:
        remove(name)
    return PruneResult(removed=missing, config_path=config.config_path())
