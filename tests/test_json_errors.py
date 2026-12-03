"""Under --json a failure is a JSON document on stdout, not a line of text."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).parent.parent / "llmctl"


def test_every_command_takes_the_shared_json_option():
    # Static, so a new command that defines its own --json cannot slip through.
    own = []
    for path in PACKAGE.rglob("*.py"):
        if path == PACKAGE / "ui" / "console.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and node.value == "--json":
                own.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    assert own == []
