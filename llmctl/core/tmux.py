"""A typed wrapper around the one tmux session the server runs in."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from typing import NoReturn

from pydantic import BaseModel, ConfigDict

WINDOW = "server"
# tmux has no "unlimited" scrollback; this is large, and memory is used only as it fills.
SCROLLBACK_LINES = 1_000_000


class TmuxError(RuntimeError):
    pass


class SessionExists(TmuxError):
    """The session is already there: another start got to it first."""


class TmuxSession(BaseModel):
    """One named tmux session. Methods are no-ops when it does not exist."""

    model_config = ConfigDict(frozen=True)

    name: str

    @staticmethod
    def available() -> bool:
        return shutil.which("tmux") is not None

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["tmux", *args], capture_output=True, text=True)

    def _refuse_if_exists(self) -> None:
        if self.exists():
            raise SessionExists(f"a tmux session named {self.name!r} already exists")

    def exists(self) -> bool:
        # "=" makes tmux match the name exactly instead of by prefix.
        return self.available() and self._run("has-session", "-t", f"={self.name}").returncode == 0

    def socket(self) -> str | None:
        """The socket of the tmux server holding the session, or None if it is not found."""
        result = self._run("display-message", "-p", "-t", f"={self.name}:", "#{socket_path}")
        return (result.stdout.strip() or None) if result.returncode == 0 else None

    def missing_from(self, socket: str) -> bool:
        """True only if the tmux server at `socket` answers and has no such session.

        No server there, or tmux failing, proves nothing: the session may be on
        a server this process cannot reach (a private /tmp, say).
        """
        if not self.available():
            return False
        listed = subprocess.run(
            ["tmux", "-S", socket, "list-sessions", "-F", "#{session_name}"],
            capture_output=True,
            text=True,
        )
        return listed.returncode == 0 and self.name not in listed.stdout.splitlines()

    def create(self, command: Sequence[str]) -> None:
        """Start `command` detached. The session ends when the command exits."""
        if not self.available():
            raise TmuxError("tmux is not installed")
        self._refuse_if_exists()
        result = self._run("new-session", "-d", "-s", self.name, "-n", WINDOW, *command)
        if result.returncode != 0:
            self._refuse_if_exists()  # lost a race between the check above and new-session
            raise TmuxError(result.stderr.strip() or "tmux refused to create the session")

    def create_interactive(
        self,
        command: Sequence[str],
        *,
        cwd: str,
        env: dict[str, str],
        scrollback: int = SCROLLBACK_LINES,
    ) -> None:
        """Start an interactive program detached, with a deep scrollback.

        History depth is fixed when a window is created, so the session starts
        with a placeholder window, gets its options, and only then opens the
        real one. The session ends when the program exits.
        """
        if not self.available():
            raise TmuxError("tmux is not installed")
        self._refuse_if_exists()
        target = f"={self.name}"
        result = self._run("new-session", "-d", "-s", self.name, "-n", "init", "-c", cwd)
        if result.returncode != 0:
            # Not ours to kill: if it exists now, another start created it.
            self._refuse_if_exists()
            raise TmuxError(result.stderr.strip() or "tmux new-session failed")
        steps = [
            ["set-option", "-t", f"{target}:", "history-limit", str(scrollback)],
            ["set-option", "-t", f"{target}:", "mouse", "on"],  # wheel scrolls the history
        ]
        window = ["new-window", "-t", f"{target}:", "-n", WINDOW, "-c", cwd]
        for key, value in env.items():
            window += ["-e", f"{key}={value}"]
        steps += [[*window, *command], ["kill-window", "-t", f"{target}:init"]]
        for step in steps:
            result = self._run(*step)
            if result.returncode != 0:
                self._run("kill-session", "-t", target)
                raise TmuxError(result.stderr.strip() or f"tmux {step[0]} failed")

    def pid(self) -> int | None:
        """The process running in the session: the command given to `create`."""
        result = self._run("list-panes", "-t", f"={self.name}:{WINDOW}", "-F", "#{pane_pid}")
        try:
            return int(result.stdout.split()[0])
        except (IndexError, ValueError):
            return None

    def interrupt(self) -> bool:
        """Press Ctrl-C in the session: a graceful stop for llama-server."""
        if not self.exists():
            return False
        return self._run("send-keys", "-t", f"={self.name}:{WINDOW}", "C-c").returncode == 0

    def kill(self) -> bool:
        """True if a session was actually killed."""
        if not self.exists():
            return False
        return self._run("kill-session", "-t", f"={self.name}").returncode == 0

    def attach(self) -> NoReturn:
        """Hand the terminal to tmux; this call does not return."""
        # From inside tmux, attaching would nest sessions; switch the client instead.
        verb = "switch-client" if os.environ.get("TMUX") else "attach-session"
        os.execvp("tmux", ["tmux", verb, "-t", f"={self.name}"])
