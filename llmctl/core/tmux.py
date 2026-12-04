"""A typed wrapper around the one tmux session the server runs in."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
from collections.abc import Sequence
from typing import NoReturn

from pydantic import BaseModel, ConfigDict

WINDOW = "server"
# tmux has no "unlimited" scrollback; this is large, and memory is used only as it fills.
SCROLLBACK_LINES = 1_000_000


def _pane_id(printed: str) -> str | None:
    """The pane id `new-window -P` printed, or None if there is none.

    It is the first line: an after-new-window hook in the user's tmux.conf can
    print to the same output after it.
    """
    first = printed.split("\n", 1)[0].strip()
    return first if re.fullmatch(r"%\d+", first) else None


class TmuxError(RuntimeError):
    pass


class SessionExists(TmuxError):
    """The session is already there: another start got to it first."""


class TmuxServer(BaseModel):
    """One tmux server, told apart from a later one at the same socket path."""

    socket: str  # absolute
    pid: int
    started: int  # tmux's start_time, in seconds since the epoch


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

    def running(self, pane: str | None) -> bool:
        """True while the program in `pane` of this session still runs.

        The session alone does not say so: under remain-on-exit the pane stays,
        dead, after its program exits, and a window or pane someone opened keeps
        the session up. With no pane known, the session existing is all there is.
        """
        if pane is None:
            return self.exists()
        if not self.available():
            return False
        listed = self._run(
            "list-panes", "-s", "-t", f"={self.name}", "-F", "#{pane_id} #{pane_dead}"
        )
        return listed.returncode == 0 and f"{pane} 0" in listed.stdout.splitlines()

    def server(self) -> TmuxServer | None:
        """The tmux server holding the session, or None if it is not found."""
        result = self._run(
            "display-message", "-p", "-t", f"={self.name}:", "#{pid} #{start_time} #{socket_path}"
        )
        try:
            pid, started, socket = result.stdout.rstrip("\n").split(" ", 2)
            # tmux gives the path as the server was started with, maybe relative to
            # where this client runs; a later prune runs elsewhere.
            return TmuxServer(socket=os.path.abspath(socket), pid=int(pid), started=int(started))
        except ValueError:
            return None

    def missing_from(self, server: TmuxServer) -> bool:
        """True only if `server` itself answers and has no such session.

        No server at its socket, another server there (the socket file was
        removed and a new server took the path, or a private /tmp has its own),
        or tmux failing proves nothing: the session may be on a server this
        process cannot reach.
        """
        if not self.available():
            return False
        listed = subprocess.run(
            [
                "tmux",
                "-S",
                server.socket,
                "list-sessions",
                "-F",
                "#{pid} #{start_time} #{session_name}",
            ],
            capture_output=True,
            text=True,
        )
        rows = [line.split(" ", 2) for line in listed.stdout.splitlines()]
        same = f"{server.pid} {server.started}"
        return (
            listed.returncode == 0
            and bool(rows)
            and all(len(row) == 3 and " ".join(row[:2]) == same for row in rows)
            and self.name not in (row[2] for row in rows)
        )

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
        tags: dict[str, str] | None = None,
    ) -> str | None:
        """Start an interactive program detached, with a deep scrollback.

        History depth is fixed when a window is created, so the session starts
        with a placeholder window, gets its options, and only then opens the
        real one. Returns the id of the program's pane, if tmux gave it. The
        session ends when the program exits, unless remain-on-exit or another
        window keeps it up: see `running`. `tags` are kept on the session, for
        `tag` to read back; no value may end in ";".
        """
        if not self.available():
            raise TmuxError("tmux is not installed")
        self._refuse_if_exists()
        target = f"={self.name}"
        # The tags go in the same tmux call as the session, so that no one finds the
        # session without them; if new-session fails, tmux runs none of them.
        tagging = []
        for key, value in (tags or {}).items():
            tagging += [";", "set-option", "-t", f"{target}:", f"@{key}", value]
        result = self._run("new-session", "-d", "-s", self.name, "-n", "init", "-c", cwd, *tagging)
        if result.returncode != 0:
            # Not ours to kill: if it exists now, another start created it.
            self._refuse_if_exists()
            raise TmuxError(result.stderr.strip() or "tmux new-session failed")
        steps = [
            ["set-option", "-t", f"{target}:", "history-limit", str(scrollback)],
            ["set-option", "-t", f"{target}:", "mouse", "on"],  # wheel scrolls the history
        ]
        window = ["new-window", "-P", "-F", "#{pane_id}", "-t", f"{target}:", "-n", WINDOW]
        window += ["-c", cwd]
        for key, value in env.items():
            window += ["-e", f"{key}={value}"]
        steps += [[*window, *command], ["kill-window", "-t", f"{target}:init"]]
        pane = None
        for step in steps:
            result = self._run(*step)
            if result.returncode != 0:
                self._run("kill-session", "-t", target)
                raise TmuxError(result.stderr.strip() or f"tmux {step[0]} failed")
            if step[0] == "new-window":
                pane = _pane_id(result.stdout)
        return pane

    def tag(self, key: str) -> str | None:
        """The tag `create_interactive` kept on the session, or None without one."""
        result = self._run("show-options", "-v", "-t", f"={self.name}:", f"@{key}")
        return result.stdout.removesuffix("\n") if result.returncode == 0 else None

    def pid(self) -> int | None:
        """The process running in the session: the command given to `create`."""
        result = self._run("list-panes", "-t", f"={self.name}:{WINDOW}", "-F", "#{pane_pid}")
        try:
            return int(result.stdout.split()[0])
        except (IndexError, ValueError):
            return None

    def interrupt(self) -> bool:
        """Send SIGINT to the program in the session: a graceful stop for llama-server.

        A Ctrl-C pressed in the pane would not always arrive: in copy mode (someone
        attached and scrolled back) tmux takes the key itself. The signal goes to the
        pane's process group, as Ctrl-C's does, so a shell tmux ran the command under
        passes it on too: tmux starts each pane's process as a group of its own.
        True if the signal was sent.
        """
        if not self.available():
            return False
        listed = self._run(
            "list-panes",
            "-t",
            f"={self.name}:{WINDOW}",
            "-F",
            "#{pane_id} #{pane_pid} #{pane_dead}",
        )
        try:
            panes = [line.split() for line in listed.stdout.splitlines()]
            # The window's first pane by age, not by position: tmux numbers panes in
            # the order they were made, and one split in before it would come first.
            _, pid, dead = min(panes, key=lambda pane: int(pane[0].removeprefix("%")))
            group = int(pid)
        except (IndexError, ValueError):  # no panes, or a line not as asked for
            return False
        if dead != "0":  # kept under remain-on-exit: its pid may be another process's now
            return False
        try:
            os.killpg(group, signal.SIGINT)
        except OSError:  # it exited since, or is not ours to signal
            return False
        return True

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
