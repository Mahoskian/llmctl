"""`llmctl model` -- the models llmctl knows about: list, add, scan, remove, prune."""

from __future__ import annotations

from pathlib import Path

import typer

from ..core import config, library
from ..core.models import (
    AddResult,
    ModelInfo,
    ModelList,
    PruneResult,
    RemoveResult,
    ScanResult,
)
from ..ui import views
from ..ui.console import emit

app = typer.Typer(no_args_is_help=True, help="The models llmctl knows about.")


def list_() -> ModelList:
    """The configured models."""
    cfg = config.load()
    models = []
    for name, model in cfg.models.items():
        exists = model.file.exists()
        models.append(
            ModelInfo(
                name=name,
                ctx=model.ctx,
                file=model.file,
                exists=exists,
                size_bytes=model.file.stat().st_size if exists else None,
            )
        )
    return ModelList(config_path=config.config_path(), models=models)


def add(
    file: Path,
    *,
    name: str | None = None,
    ctx: int = library.DEFAULT_CTX,
    mmproj: Path | None = None,
    args: list[str] | None = None,
) -> AddResult:
    """Register one model file in the config."""
    return library.add(file, name=name, ctx=ctx, mmproj=mmproj, args=args)


def scan(directory: Path | None = None, *, add_new: bool = False) -> ScanResult:
    """Find model files under `directory`; with `add_new`, register the new ones."""
    return library.scan(directory, add_new=add_new)


def remove(name: str, *, delete_files: bool = False) -> RemoveResult:
    """Forget a model; with `delete_files`, also delete its file from disk."""
    return library.remove(name, delete_files=delete_files)


def prune() -> PruneResult:
    """Forget every model whose file is gone from disk."""
    return library.prune()


@app.command("list")
def list_command(
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Show the configured models."""
    emit(list_(), as_json, views.show_models)


@app.command("add", no_args_is_help=True)
def add_command(
    file: Path = typer.Argument(..., help="Path to a .gguf model file."),
    name: str | None = typer.Option(None, "--name", help="Name to use (default: from the file)."),
    ctx: int = typer.Option(library.DEFAULT_CTX, "--ctx", "-c", help="Default context size."),
    mmproj: Path | None = typer.Option(None, "--mmproj", help="Vision component, if not obvious."),
    arg: list[str] = typer.Option(
        None, "--arg", help="Extra llama-server flag for this model; repeat for more."
    ),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Register a model file in the config."""
    emit(add(file, name=name, ctx=ctx, mmproj=mmproj, args=arg or None), as_json, views.show_add)


@app.command("scan")
def scan_command(
    directory: Path | None = typer.Argument(None, help="Folder to search (default: LM Studio's)."),
    add_new: bool = typer.Option(False, "--add", help="Register every model not yet configured."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Find model files on disk that are not configured yet."""
    emit(scan(directory, add_new=add_new), as_json, views.show_scan)


@app.command("remove", no_args_is_help=True)
def remove_command(
    name: str = typer.Argument(..., help="Model name, as shown by `llmctl model list`."),
    delete_files: bool = typer.Option(
        False, "--delete-files", help="Also delete the model file from disk. Cannot be undone."
    ),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Remove a model from the config, keeping its file unless told otherwise."""
    emit(remove(name, delete_files=delete_files), as_json, views.show_remove)


@app.command("prune")
def prune_command(
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Remove every model whose file no longer exists."""
    emit(prune(), as_json, views.show_prune)
