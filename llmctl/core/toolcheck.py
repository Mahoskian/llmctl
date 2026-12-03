"""One request that shows whether a model can drive tools at all.

A coding agent is tool calls all the way down, so a model whose chat template
or training cannot produce one is better found here than hours into a run.
"""

from __future__ import annotations

import json
import time

from . import server
from .models import ToolCheck

TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from disk and return its contents.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path of the file."}},
            "required": ["path"],
        },
    },
}
PROMPT = "What does the file /etc/hostname contain? Use the read_file tool to find out."


def run(url: str, timeout: float = 600.0) -> ToolCheck:
    began = time.monotonic()
    reply = server.chat(
        url,
        {
            "messages": [{"role": "user", "content": PROMPT}],
            "tools": [TOOL],
            "max_tokens": 1024,
        },
        timeout=timeout,
    )
    seconds = round(time.monotonic() - began, 1)
    try:
        message = reply["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return ToolCheck(ok=False, detail="the reply had no message", seconds=seconds)
    return judge(message, seconds)


def judge(message: dict, seconds: float | None = None) -> ToolCheck:
    """Decide whether `message` is a usable call to the read_file tool."""
    content = (message.get("content") or "")[:300] or None
    calls = message.get("tool_calls") or []
    if not calls:
        return ToolCheck(
            ok=False,
            detail="the model answered in text instead of calling the tool",
            content=content,
            seconds=seconds,
        )
    function = calls[0].get("function") or {}
    name = function.get("name")
    raw = function.get("arguments")
    try:
        arguments = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return ToolCheck(
            ok=False,
            detail="the tool call's arguments were not valid JSON",
            tool=name,
            content=str(raw)[:300],
            seconds=seconds,
        )
    if not isinstance(arguments, dict) or not isinstance(arguments.get("path"), str):
        return ToolCheck(
            ok=False,
            detail="the tool call is missing the required 'path' argument",
            tool=name,
            content=str(raw)[:300],
            seconds=seconds,
        )
    if name != "read_file":
        return ToolCheck(
            ok=False,
            detail=f"the model called a tool that does not exist: {name!r}",
            tool=name,
            arguments=arguments,
            seconds=seconds,
        )
    return ToolCheck(
        ok=True, detail="well-formed tool call", tool=name, arguments=arguments, seconds=seconds
    )
