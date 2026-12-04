"""Building the llama-server command line and talking to a running server."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from pydantic import BaseModel

from .config import Config, Model, state_dir
from .errors import ErrorCode
from .models import LlmctlError, RoutedModel, RouterModel, RouterPlan, ServePlan

# The router's presets file, in the state directory; written from the config at each start.
PRESETS_FILE = "presets.ini"

# Every spelling llama-server takes (common/arg.cpp) for the options llmctl sets in a preset:
# a model's args may not set them, as on a single server's command line llmctl's come last.
_OWN_OPTIONS = {
    *("m", "model", "mm", "mmproj", "mmproj-auto", "no-mmproj", "no-mmproj-auto"),
    *("c", "ctx-size", "fitt", "fit-target", "jinja", "no-jinja", "np", "parallel"),
}
# Section names and keys llama-server's presets parser (common/preset.cpp) reads as written:
# it rewrites what follows a ':' in a name, so names are held to the ones `model add` gives.
_PRESET_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_PRESET_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
# A word of the args that starts like this is a negative number, so a value, not a flag.
_NEGATIVE = re.compile(r"-\.?\d")


def _check_slots(ctx: int, parallel: int) -> None:
    """Refuse a number of slots llama-server cannot serve `ctx` with."""
    if parallel < 1:
        raise LlmctlError(
            f"parallel must be 1 or more, not {parallel}", code=ErrorCode.INVALID_ARGUMENT
        )
    # Each slot would get 0 tokens. ctx 0 is the model's own context, which llmctl does not know.
    if 0 < ctx < parallel:
        raise LlmctlError(
            f"{parallel} slots cannot share {ctx} tokens",
            code=ErrorCode.INVALID_ARGUMENT,
            hint="use fewer or a larger --ctx",
        )


def plan(
    cfg: Config,
    name: str,
    model: Model,
    *,
    ctx: int | None = None,
    host: str | None = None,
    port: int | None = None,
    headroom: int | None = None,
    parallel: int | None = None,
    vision: bool = False,
    extra: list[str] | None = None,
) -> ServePlan:
    """Everything needed to serve `model`. Overrides win over the config."""
    ctx = ctx or model.ctx
    host = host or cfg.host
    port = port or cfg.port
    headroom = cfg.headroom if headroom is None else headroom
    parallel = model.parallel if parallel is None else parallel
    _check_slots(ctx, parallel)
    vision = vision and model.mmproj is not None

    cmd = [str(cfg.server), "-m", str(model.file)]
    cmd += ["--mmproj", str(model.mmproj)] if vision else ["--no-mmproj"]
    cmd += model.args
    cmd += [
        "-c", str(ctx),
        "-fitt", str(headroom),
        "--jinja",
        "--parallel", str(parallel),
        "--alias", name,  # the model id API clients see, instead of the file path
        "--host", host,
        "--port", str(port),
    ]  # fmt: skip
    cmd += extra or []
    return ServePlan(
        model=name,
        file=model.file,
        ctx=ctx,
        host=host,
        port=port,
        headroom=headroom,
        vision=vision,
        parallel=parallel,
        command=cmd,
    )


def router_plan(
    cfg: Config,
    *,
    ctx: int | None = None,
    host: str | None = None,
    port: int | None = None,
    headroom: int | None = None,
    parallel: int | None = None,
    vision: bool = False,
) -> RouterPlan:
    """Everything needed to serve every configured model from one router. Overrides win
    over the config, for every model."""
    if not cfg.models:
        raise LlmctlError(
            "the config has no models for the router to serve",
            code=ErrorCode.MODEL_NOT_FOUND,
            hint="add one with 'llmctl model add' or 'llmctl model scan --add'",
        )
    host = host or cfg.host
    port = port or cfg.port
    headroom = cfg.headroom if headroom is None else headroom
    routed = []
    sections = {}
    for name, model in cfg.models.items():
        model_ctx = ctx or model.ctx
        slots = model.parallel if parallel is None else parallel
        try:
            _check_slots(model_ctx, slots)
        except LlmctlError as exc:
            message = f"model '{name}': {exc.message}"
            raise LlmctlError(message, code=exc.code, hint=exc.hint) from exc
        loads_mmproj = vision and model.mmproj is not None
        routed.append(
            RoutedModel(
                name=name, file=model.file, ctx=model_ctx, parallel=slots, vision=loads_mmproj
            )
        )
        sections[name] = _preset(
            name, model, ctx=model_ctx, parallel=slots, headroom=headroom, vision=loads_mmproj
        )

    presets_file = state_dir() / PRESETS_FILE
    cmd = [
        str(cfg.server),
        "--models-preset", str(presets_file),
        "--host", host,
        "--port", str(port),
    ]  # fmt: skip
    return RouterPlan(
        models=routed,
        presets_file=presets_file,
        presets=presets(sections),
        host=host,
        port=port,
        headroom=headroom,
        vision=vision,
        command=cmd,
    )


def presets(sections: dict[str, dict[str, str]]) -> str:
    """The text of a presets file: one section per model, its keys llama-server's options."""
    lines = [
        "; Written by llmctl from its config at each start of the router: edits here are lost.",
        "version = 1",
    ]
    for name, options in sections.items():
        lines += ["", f"[{name}]", *(f"{key} = {value}" for key, value in options.items())]
    return "\n".join(lines) + "\n"


def _preset(
    name: str, model: Model, *, ctx: int, parallel: int, headroom: int, vision: bool
) -> dict[str, str]:
    """The options of `model`'s section, with the values a single server of it gets."""
    if not _PRESET_NAME.fullmatch(name):
        raise LlmctlError(
            f"model '{name}' cannot be named in llama-server's presets file",
            code=ErrorCode.BAD_CONFIG,
            hint="rename it with letters, digits, '-', '_' and '.'",
        )
    options = {"model": str(model.file)}
    options |= {"mmproj": str(model.mmproj)} if vision else {"no-mmproj": "true"}
    options |= {
        key: value for key, value in _args_options(name, model.args).items()
        if key not in _OWN_OPTIONS
    }  # fmt: skip
    options |= {"c": str(ctx), "fitt": str(headroom), "jinja": "true", "parallel": str(parallel)}
    for key, value in options.items():
        # The parser ends a value at a comment or a line break, and strips the spaces around it.
        if any(mark in value for mark in ";#\r\n") or value != value.strip():
            raise LlmctlError(
                f"model '{name}': cannot write {key} = {value!r} in llama-server's presets file",
                code=ErrorCode.BAD_CONFIG,
                hint="a value there cannot hold ';', '#' or a line break, "
                "nor start or end with a space",
            )
    return options


def _args_options(name: str, args: list[str]) -> dict[str, str]:
    """A model's extra llama-server flags as preset keys: `--temp 1.0` is `temp = 1.0`, and a
    flag with no value, such as `--no-op-offload`, is `no-op-offload = true`."""
    options: dict[str, str] = {}
    index = 0
    while index < len(args):
        word = args[index]
        key = word.lstrip("-")
        if word.startswith("--"):
            # llama-server's command line reads "_" in a long flag as "-"; its presets
            # parser knows only the "-" spelling, and refuses the whole file for another.
            key = key.replace("_", "-")
        if not word.startswith("-") or _NEGATIVE.match(word) or not _PRESET_KEY.fullmatch(key):
            raise LlmctlError(
                f"model '{name}': cannot write '{word}' of its args in llama-server's presets file",
                code=ErrorCode.BAD_CONFIG,
                hint="there each flag is a key with at most one value, as in --temp 1.0",
            )
        if key in options:
            raise LlmctlError(
                f"model '{name}' gives {word} more than once in its args",
                code=ErrorCode.BAD_CONFIG,
                hint="llama-server's presets file holds one value per flag",
            )
        following = args[index + 1] if index + 1 < len(args) else None
        if following is not None and (not following.startswith("-") or _NEGATIVE.match(following)):
            options[key] = following
            index += 2
        else:
            options[key] = "true"
            index += 1
    return options


class Probe(BaseModel):
    """What a healthy server says about itself."""

    model: str | None = None
    ctx: int | None = None
    # Set for a router: the models it lists, none when it would not list them.
    models: list[RouterModel] | None = None


def _get(url: str, timeout: float = 2.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def chat(url: str, body: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    """POST a chat completion and return the parsed reply."""
    request = urllib.request.Request(
        f"{url}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise LlmctlError(
            f"the server rejected the request ({exc.code}): {detail}",
            code=ErrorCode.REQUEST_FAILED,
        ) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise LlmctlError(f"request to {url} failed: {exc}", code=ErrorCode.REQUEST_FAILED) from exc


def model_id(url: str) -> str | None:
    """The id the server lists for its model, as an API client would send it."""
    try:
        return _get(f"{url}/v1/models")["data"][0]["id"]
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def probe(url: str) -> Probe | None:
    """The server at `url` if it is up and done loading, else None."""
    try:
        if _get(f"{url}/health").get("status") != "ok":
            return None
    except (urllib.error.URLError, OSError, ValueError):
        return None
    try:
        props = _get(f"{url}/props")
        # A router's /props is about the router, which holds no model itself.
        if props.get("role") == "router":
            return Probe(models=router_models(url) or [])
        return Probe(
            model=props.get("model_path") or props.get("model_alias"),
            ctx=(props.get("default_generation_settings") or {}).get("n_ctx"),
        )
    except (urllib.error.URLError, OSError, ValueError, AttributeError):
        # It said it is healthy, so it is up; /props of another shape only leaves these blank.
        return Probe()


def router_models(url: str) -> list[RouterModel] | None:
    """The models the router at `url` lists, with the state of each; None if it does not
    answer with a list."""
    try:
        return [_router_model(entry) for entry in _get(f"{url}/models")["data"]]
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _router_model(entry: dict[str, Any]) -> RouterModel:
    status = entry.get("status") or {}
    # A failed load leaves the model "unloaded", as one never asked for, but flagged.
    failed = status.get("failed") is True
    return RouterModel(
        name=entry["id"],
        state=status.get("value"),
        exit_code=status.get("exit_code") if failed else None,
    )
