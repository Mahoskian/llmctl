"""Building the llama-server command line and talking to a running server."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from pydantic import BaseModel

from .config import Config, Model
from .errors import ErrorCode
from .models import LlmctlError, ServePlan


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


class Probe(BaseModel):
    """What a healthy server says about itself."""

    model: str | None = None
    ctx: int | None = None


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
        return Probe(
            model=props.get("model_path") or props.get("model_alias"),
            ctx=(props.get("default_generation_settings") or {}).get("n_ctx"),
        )
    except (urllib.error.URLError, OSError, ValueError, AttributeError):
        # It said it is healthy, so it is up; /props of another shape only leaves these blank.
        return Probe()
