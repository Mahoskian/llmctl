"""Measure a running server: generation speed, prompt speed, memory."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from . import server
from .config import state_dir
from .models import BenchHistory, BenchResult

GEN_PROMPT = "Write a Python function that merges two sorted lists, then explain it briefly."
# About 6,000 tokens of filler: long enough that prompt speed dominates the request.
LONG_PROMPT = (
    "The quick brown fox jumps over the lazy dog near the river bank. " * 420
    + "\nSummarize the text above in one sentence."
)
LAYERS = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")


def history_path() -> Path:
    return state_dir() / "bench.jsonl"


def _timings(url: str, prompt: str, max_tokens: int) -> dict:
    reply = server.chat(
        url,
        {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "cache_prompt": False,  # a cached prompt would report no prompt speed
        },
    )
    return reply.get("timings") or {}


def measure(url: str, result: BenchResult) -> BenchResult:
    """Fill in the speed fields of `result` from two requests to `url`."""
    gen = _timings(url, GEN_PROMPT, 300)
    result.gen_tokens = gen.get("predicted_n")
    if gen.get("predicted_per_second"):
        result.gen_tokens_per_s = round(gen["predicted_per_second"], 1)
    long = _timings(url, LONG_PROMPT, 16)
    result.prompt_tokens = long.get("prompt_n")
    if long.get("prompt_per_second"):
        result.prompt_tokens_per_s = round(long["prompt_per_second"])
    return result


def layers(log_lines: list[str]) -> tuple[int, int] | None:
    """(on GPU, total) from the server's load log, if it says."""
    for line in reversed(log_lines):
        if match := LAYERS.search(line):
            return int(match[1]), int(match[2])
    return None


def save(result: BenchResult) -> None:
    path = history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(result.model_dump_json() + "\n")


def history(model: str | None = None) -> BenchHistory:
    results = []
    try:
        lines = history_path().read_text(errors="replace").splitlines()
    except OSError:
        lines = []
    for line in lines:
        # A line that does not parse is skipped, as a corrupt server or job record reads
        # as absent: it is state llmctl wrote, not something the user must fix.
        try:
            results.append(BenchResult.model_validate_json(line))
        except ValueError:
            continue
    if model:
        results = [r for r in results if r.model == model]
    return BenchHistory(path=history_path(), results=results)


def new_result(model: str, file: str, ctx: int) -> BenchResult:
    return BenchResult(at=datetime.now(UTC), model=model, file=file, ctx=ctx)
