"""The root help: typer's boxed panels, with each group drawn as a small tree.

One panel holds the flat verbs; each group gets its own panel, titled with the
group's name, whose rows are its sub-verbs. So the grouping is visible at a
glance without leaving the look every other help screen has.
"""

from __future__ import annotations

from typing import Any

from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from .console import console

FLAT_TITLE = "Server"
OPTIONS = [
    ("--version", "Show the version and exit."),
    ("--install-completion", "Install completion for the current shell."),
    ("--show-completion", "Show completion for the current shell."),
    ("--help", "Show this message and exit."),
]


def _summary(command: Any) -> str:
    text = (command.help or "").strip().splitlines()
    return text[0] if text else ""


def _panel(title: str, rows: list[tuple[str, str, str]], width: int) -> Panel:
    """A bordered box of (tree glyph, name, summary) rows."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(no_wrap=True, min_width=width)
    grid.add_column(ratio=1)
    for glyph, name, summary in rows:
        grid.add_row(f"[dim]{glyph}[/][bold cyan]{escape(name)}[/]", escape(summary))
    return Panel(grid, title=title, title_align="left", border_style="dim", padding=(0, 1))


def show(group: Any, ctx: Any) -> None:
    flat: list[tuple[str, str, str]] = []
    groups: list[tuple[str, str, list[tuple[str, str, str]]]] = []
    for name in group.list_commands(ctx):
        command = group.get_command(ctx, name)
        if command is None or command.hidden:
            continue
        if not hasattr(command, "list_commands"):
            flat.append(("", name, _summary(command)))
            continue
        children = [
            (child_name, child)
            for child_name in command.list_commands(ctx)
            if (child := command.get_command(ctx, child_name)) is not None and not child.hidden
        ]
        rows = [
            ("└ " if index == len(children) - 1 else "├ ", child_name, _summary(child))
            for index, (child_name, child) in enumerate(children)
        ]
        groups.append((name, _summary(command), rows))

    every_row = flat + [row for _, _, rows in groups for row in rows]
    width = max(len(glyph + name) for glyph, name, _ in every_row)
    option_width = max(len(option) for option, _ in OPTIONS)

    console.print()
    console.print(
        f" [bold yellow]Usage:[/] [bold]{ctx.info_name}[/] "
        + escape("<verb> [<sub-verb>] [OPTIONS]"),
        highlight=False,
    )
    console.print(f"\n {escape(_summary(group))}\n", highlight=False)
    console.print(_panel("Options", [("", o, text) for o, text in OPTIONS], option_width))
    console.print(_panel(FLAT_TITLE, flat, width))
    for name, summary, rows in groups:
        title = f"[bold]{escape(name)}[/] [dim]·[/] {escape(summary.rstrip('.'))}"
        console.print(_panel(title, rows, width))
