"""Tasks handed to a harness: run one, and read back what it produced.

Each task gets a directory under the state dir:

    job.json     what was asked, where, and with which command
    out.jsonl    the harness's output as it happens, read as its harness's `output` setting says
    err.log      its stderr
    exit         its exit code, written when it ends
    lock         held while a foreground task runs (a detached one has its own tmux pane)
    summary.json its result, kept the first time it is read as finished

A foreground task and a detached one write the same files, so `result` reads
both the same way, and a task can be read back long after it ran.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from . import config
from .errors import ErrorCode
from .models import AskResult, HarnessEnv, JobList, JobPrune, LlmctlError
from .tmux import TmuxError, TmuxServer, TmuxSession

# Runs the harness, keeps its stderr and exit code, and copies its output to the
# terminal as well as the file so a detached job can be watched in tmux.
WRAPPER = '{ "$@" 2>"$LLMCTL_ERR"; echo $? >"$LLMCTL_EXIT"; } | tee "$LLMCTL_OUT"'

LOCK = "lock"
SUMMARY = "summary.json"
# Raise it whenever result() reads a job differently: summaries kept under an
# older number are then ignored and rebuilt from the job's output.
SUMMARY_VERSION = 2
# Seconds a follower waits before it looks for more output.
FOLLOW_INTERVAL = 0.25
# Seconds a foreground run that is stopped gets to end after SIGTERM, before SIGKILL.
STOP_GRACE = 2.0
# Half of a UTF-16 surrogate pair on its own: a JSON escape can spell one, UTF-8 cannot hold it.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


class Boot(BaseModel):
    """A machine, and the run of its kernel since it last booted."""

    machine: str
    id: str


class Job(BaseModel):
    id: str
    harness: str
    prompt: str
    cwd: str
    command: list[str]
    url: str | None = None  # the server it was sent to; unknown for a job written before
    session_id: str | None = None
    approval: str | None = None
    worktree: str | None = None
    started_at: datetime
    detached: bool = False
    tmux_session: str | None = None
    tmux_server: TmuxServer | None = None  # the one that holds the session
    tmux_pane: str | None = None  # the job's own pane; its session can outlive it
    boot: Boot | None = None  # where it started; a later boot there proves it over
    # How its output is read, fixed when it starts so a later change to the harness's
    # setting does not change how it reads. A job written before the setting existed
    # was read as stream-json, so it still is.
    output: str = "stream-json"


def jobs_dir() -> Path:
    return config.state_dir() / "jobs"


def _dir(job_id: str) -> Path:
    return jobs_dir() / job_id


def load(job_id: str) -> Job | None:
    try:
        return Job.model_validate_json((_dir(job_id) / "job.json").read_text())
    except (OSError, ValueError):
        return None


def _new_id() -> str:
    """A job id no earlier job has used, so a new run never reads an old one's files."""
    while True:
        job_id = secrets.token_hex(3)
        if not _dir(job_id).exists():
            return job_id


def build(
    name: str,
    prompt: str,
    settings: HarnessEnv,
    *,
    resume: str | None = None,
    approval: str | None = None,
    worktree: str | None = None,
    extra: list[str] | None = None,
) -> Job:
    """Work out the headless command for `prompt`, without running it."""
    cfg = config.load()
    harness = cfg.harnesses.get(name)
    if harness is None:
        known = ", ".join(cfg.harnesses) or "none"
        raise LlmctlError(
            f"unknown harness '{name}' (known: {known})", code=ErrorCode.HARNESS_NOT_FOUND
        )
    if harness.ask is None:
        raise LlmctlError(
            f"harness '{name}' has no headless mode configured (it needs an 'ask' setting)",
            code=ErrorCode.UNSUPPORTED,
        )
    if not prompt.strip():
        raise LlmctlError("nothing to ask: the prompt is empty", code=ErrorCode.INVALID_ARGUMENT)
    if approval is None:
        approval = "auto-edit" if "auto-edit" in harness.approvals else None
    elif harness.approvals and approval not in harness.approvals:
        raise LlmctlError(
            f"harness '{name}' has no approval mode '{approval}' "
            f"(it has: {', '.join(harness.approvals)})",
            code=ErrorCode.INVALID_ARGUMENT,
        )
    if worktree and not harness.worktree:
        raise LlmctlError(
            f"harness '{name}' has no worktree support configured", code=ErrorCode.UNSUPPORTED
        )

    cwd = os.getcwd()
    if resume:
        earlier = load(resume)
        if earlier is not None:  # a job id: continue its conversation, where it ran
            if earlier.session_id is None:
                raise LlmctlError(
                    f"job {resume} has no conversation to resume", code=ErrorCode.NO_CONVERSATION
                )
            session_id, cwd = earlier.session_id, earlier.cwd
        else:
            session_id = resume  # the harness's own session id
        session_args = harness.resume
    else:
        session_id = str(uuid.uuid4()) if harness.new_session else None
        session_args = harness.new_session

    parts = [*harness.command, *harness.ask, *session_args]
    if worktree:
        parts += harness.worktree
    values = {
        "url": settings.url,
        "model": settings.model,
        "key": settings.variables["OPENAI_API_KEY"],
        "approval": approval or "",
        "session": session_id or "",
        "worktree": worktree or "",
    }
    try:
        command = [word.format(**values) for word in parts]
    except (KeyError, IndexError, ValueError) as exc:
        raise LlmctlError(
            f"harness '{name}' has a bad placeholder: {exc}", code=ErrorCode.BAD_CONFIG
        ) from exc
    command += [*(extra or []), prompt]
    return Job(
        id=_new_id(),
        harness=name,
        prompt=prompt,
        cwd=cwd,
        command=command,
        url=settings.url,
        session_id=session_id,
        approval=approval,
        worktree=worktree,
        started_at=datetime.now(UTC),
        output=output_format(harness.output),
    )


def _paths(job_id: str) -> dict[str, str]:
    folder = _dir(job_id)
    return {
        "LLMCTL_OUT": str(folder / "out.jsonl"),
        "LLMCTL_ERR": str(folder / "err.log"),
        "LLMCTL_EXIT": str(folder / "exit"),
    }


def _save(job: Job) -> None:
    folder = _dir(job.id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.json").write_text(job.model_dump_json(indent=2))


def run(
    job: Job,
    settings: HarnessEnv,
    *,
    detach: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_job: Callable[[str], None] | None = None,
) -> AskResult:
    """Run `job`: to completion, or detached in its own tmux session.

    With `on_event`, each event of its output is passed to it as it is written,
    and the job, detached or not, is followed until it is over; `on_job` is given
    its id first. A streamed foreground run that ends early (its reader gone, Ctrl-C,
    SIGTERM, a hangup) stops the harness and everything it started; a detached one
    keeps running. Without `on_event`, a foreground run is an ordinary child process.
    """
    if not Path(job.cwd).is_dir():
        raise LlmctlError(f"directory not found: {job.cwd}", code=ErrorCode.FILE_NOT_FOUND)
    env = {**settings.variables, **_paths(job.id)}
    wrapped = ["sh", "-c", WRAPPER, "sh", *job.command]
    job.boot = _boot()
    if detach:
        session = TmuxSession(name=f"{config.load().session}-job-{job.id}")
        job.detached, job.tmux_session = True, session.name
        _save(job)
        try:
            job.tmux_pane = session.create_interactive(wrapped, cwd=job.cwd, env=env)
        except TmuxError as exc:
            raise LlmctlError(str(exc), code=ErrorCode.TMUX_FAILED) from exc
        # A later llmctl may talk to another tmux server; prune asks this one.
        job.tmux_server = session.server()
        _save(job)
    else:
        _dir(job.id).mkdir(parents=True, exist_ok=True)
        with open(_dir(job.id) / LOCK, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _save(job)
            # The lock is the wrapper's stderr, so sh and tee hold it until the
            # output is all written, even if this process is killed first. The
            # harness sends its stderr to err.log instead, so it does not hold
            # the lock; a process it leaves behind still holding its output does
            # keep tee, and so the job, running until that process exits.
            options: dict[str, Any] = {
                "cwd": job.cwd,
                "env": {**os.environ, **env},
                "stdout": subprocess.DEVNULL,
                "stderr": lock,
            }
            if on_event is None:
                # As any command run from a shell: Ctrl-C, a hangup, job control,
                # `timeout` and the terminal reach the harness as they reach llmctl.
                subprocess.run(wrapped, check=False, **options)
            else:
                # In a session of its own, so that stopping the run reaches all of it
                # and no read of the terminal can stop it: with no terminal, a prompt
                # fails at once. A terminal's input is not given to it either.
                process = subprocess.Popen(
                    wrapped,
                    stdin=subprocess.DEVNULL if os.isatty(0) else None,
                    start_new_session=True,
                    **options,
                )
        if on_event is not None:
            # Closing this copy of the lock left it held: the wrapper has its own.
            return _follow_to_the_end(process, job.id, on_event, on_job)
    return result(job.id) if on_event is None else follow(job.id, on_event, on_job=on_job)


def _follow_to_the_end(
    process: subprocess.Popen[bytes],
    job_id: str,
    on_event: Callable[[dict[str, Any]], None],
    on_job: Callable[[str], None] | None,
) -> AskResult:
    """Follow the streamed foreground run `process` of `job_id` until it is over; if
    following ends early (its reader gone, an interrupt, SIGTERM, a hangup, any error),
    stop the run with all it started, which frees its lock, and let the error go on."""
    with process:
        try:
            with _signals_end_the_run():
                return follow(job_id, on_event, on_job=on_job)  # over: the wrapper has exited
        except BaseException:
            _stop(process)
            raise


def _stop(process: subprocess.Popen[bytes]) -> None:
    """End `process` and all it started, its whole process group: politely, then by force."""
    for signum in (signal.SIGTERM, signal.SIGKILL):
        deadline = time.monotonic() + STOP_GRACE
        try:
            os.killpg(process.pid, signum)
            while time.monotonic() < deadline:
                process.poll()  # reaped, the wrapper is no longer one of the group
                os.killpg(process.pid, 0)
                time.sleep(0.02)
        except ProcessLookupError:
            return  # none of the group is left
        except PermissionError:
            return  # only processes this user may not signal are left, a sudo say


@contextlib.contextmanager
def _signals_end_the_run() -> Iterator[None]:
    """While it lasts, SIGTERM and a hangup (the terminal closed) end the program as an
    interrupt does, so the run is stopped: in a session of its own, it gets neither
    itself. One already ignored (nohup) stays ignored, and the handlers found are put
    back after. Only the main thread can set a signal handler."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {
        signum: signal.signal(signum, _ended_by)
        for signum in (signal.SIGTERM, signal.SIGHUP)
        if signal.getsignal(signum) is not signal.SIG_IGN
    }
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, signal.SIG_DFL if handler is None else handler)


def _ended_by(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


def _held(job_id: str) -> bool:
    """True while a foreground run of `job_id` still holds its lock."""
    try:
        with open(_dir(job_id) / LOCK) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False
    except OSError:
        return False


def _event(line: str) -> dict[str, Any] | None:
    """The JSON event on `line`; None for a line that is not a JSON object.

    A lone surrogate in it is replaced with U+FFFD, as bytes that are not UTF-8 are,
    so the event can be written out as JSON again.
    """
    try:
        event = json.loads(line)
    except ValueError:
        return None
    if not isinstance(event, dict):
        return None
    if "\\u" in line:  # only an escape can spell a surrogate
        text = json.dumps(event, ensure_ascii=False)
        if _LONE_SURROGATE.search(text):
            event = json.loads(_LONE_SURROGATE.sub("\ufffd", text))
    return event


def _events(path: Path) -> list[dict[str, Any]]:
    """The JSON events in `path`; lines that are not JSON objects are skipped."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return []
    return [event for line in lines if (event := _event(line)) is not None]


def _text(event: dict[str, Any]) -> str:
    """The visible text of an assistant event."""
    content = (event.get("message") or {}).get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict)).strip()
    return ""


def _tail(path: Path, lines: int = 5) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").strip().splitlines()[-lines:])
    except OSError:
        return ""


class OutputFormat(Protocol):
    """How a harness's headless output is read."""

    def progress(self, output: Path) -> str:
        """How far a running job has got, from its output so far."""
        ...

    def finish(self, output: Path, out: AskResult) -> None:
        """Fill in `out` (its answer, `ok`, ...) from a finished job's output.

        `out.exit_code` is already set.
        """
        ...

    def event(self, line: str) -> dict[str, Any] | None:
        """The event one line of output stands for, to pass on as it is written; None
        for a line that is none."""
        ...


class StreamJson:
    """One JSON event per line, the last a `result` event (Qwen Code's stream-json)."""

    def progress(self, output: Path) -> str:
        events = _events(output)
        said = [text for e in events if e.get("type") == "assistant" and (text := _text(e))]
        return f"{len(events)} events so far" + (f"; last: {said[-1][:200]}" if said else "")

    def finish(self, output: Path, out: AskResult) -> None:
        events = _events(output)
        final = next((e for e in reversed(events) if e.get("type") == "result"), None)
        if final is not None:
            out.answer = final.get("result") if isinstance(final.get("result"), str) else None
            out.session_id = final.get("session_id") or out.session_id
            out.turns = final.get("num_turns")
            if isinstance(final.get("duration_ms"), int | float):
                out.seconds = round(final["duration_ms"] / 1000, 1)
            usage = final.get("usage") or {}
            out.input_tokens = usage.get("input_tokens")
            out.output_tokens = usage.get("output_tokens")
            out.denials = [
                str(d.get("tool_name") or d) if isinstance(d, dict) else str(d)
                for d in final.get("permission_denials") or []
            ]
            out.ok = out.exit_code == 0 and not final.get("is_error")
        elif out.exit_code == 0 and not events:
            # A harness that prints plain text rather than events.
            Text().finish(output, out)

    def event(self, line: str) -> dict[str, Any] | None:
        return _event(line)  # a line that is not an event is skipped, as finish() skips it


class Text:
    """Plain text: the output itself is the answer."""

    def progress(self, output: Path) -> str:
        try:
            lines = [
                line for line in output.read_text(errors="replace").splitlines() if line.strip()
            ]
        except OSError:
            lines = []
        return f"{len(lines)} lines so far" + (
            f"; last: {lines[-1].strip()[:200]}" if lines else ""
        )

    def finish(self, output: Path, out: AskResult) -> None:
        # The whole output as printed (newline="" keeps its line ends), less the
        # blank space around it; the first line keeps its indentation.
        try:
            with output.open(errors="replace", newline="") as f:
                text = f.read().rstrip()
        except OSError:
            text = ""
        blank = text[: len(text) - len(text.lstrip())]
        text = text[max(blank.rfind("\n"), blank.rfind("\r")) + 1 :]
        out.answer = text or None
        out.ok = out.exit_code == 0 and bool(text)

    def event(self, line: str) -> dict[str, Any] | None:
        return {"type": "text", "text": line}  # every line, blank ones too: all of it is the answer


FORMATS: dict[str, OutputFormat] = {"stream-json": StreamJson(), "text": Text()}


def output_format(name: str) -> str:
    """The format a harness's `output` setting names; one not known is read as text."""
    return name if name in FORMATS else "text"


class _Summary(BaseModel):
    version: int
    result: AskResult


def _summary(job_id: str) -> AskResult | None:
    """The result kept when the job was first read as finished, if there is one."""
    try:
        kept = _Summary.model_validate_json((_dir(job_id) / SUMMARY).read_text())
    except (OSError, ValueError):
        return None  # none yet, or unreadable: read the output again and rewrite it
    if kept.version != SUMMARY_VERSION:
        return None  # read the old way: read the output again and rewrite it
    kept.result.output_path = _dir(job_id) / "out.jsonl"  # still right if the state dir moved
    return kept.result


def _keep_summary(job_id: str, out: AskResult) -> None:
    """Write `out` as the job's summary; a reader never sees half of one."""
    partial = _dir(job_id) / f".{SUMMARY}.{secrets.token_hex(4)}"
    try:
        partial.write_text(_Summary(version=SUMMARY_VERSION, result=out).model_dump_json(indent=2))
        os.replace(partial, _dir(job_id) / SUMMARY)
    except OSError:
        # Not kept (read-only, disk full): the next read parses the output again.
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)


def result(job_id: str) -> AskResult:
    """Where `job_id` stands, read from its files.

    A finished job's result is kept in its summary file the first time it is
    read, so later reads do not parse its output again.
    """
    job = load(job_id)
    if job is None:
        raise LlmctlError(
            f"unknown job '{job_id}'",
            code=ErrorCode.JOB_NOT_FOUND,
            hint="see 'llmctl harness jobs'",
        )
    folder = _dir(job_id)
    cached = _summary(job_id)
    if cached is not None:
        return cached
    out = AskResult(
        job=job.id,
        harness=job.harness,
        state="running",
        session_id=job.session_id,
        prompt=job.prompt,
        cwd=job.cwd,
        approval=job.approval,
        worktree=job.worktree,
        started_at=job.started_at,
        output_path=folder / "out.jsonl",
    )
    # Whether anything of the job still runs is asked once, before its files are
    # read: its lock, or for a detached job its own program in tmux, not its
    # session, which a dead pane or another window can keep up after the job ends.
    # Its exit code is written before that program or the lock goes, so a job
    # already over here has its exit code there, or never wrote one; asked after
    # the read, a job that ends normally in between would look killed. And the
    # exit code comes before tee has copied the last of the output, so only a job
    # over before the read has all of its output read: one not over whose output
    # does not yet read as a success is still running, not failed, or
    # `result --wait` would stop on it.
    session = TmuxSession(name=job.tmux_session) if job.tmux_session else None
    in_tmux = session is not None and session.running(job.tmux_pane)
    over = not in_tmux and not _held(job_id)
    try:
        exit_code = int((folder / "exit").read_text().strip())
    except (OSError, ValueError):
        exit_code = None

    if exit_code is None and over:
        out.state = "lost"
        out.detail = "it ended without reporting an exit code (killed, or the machine restarted)"
        return out
    reader = FORMATS[output_format(job.output)]
    if exit_code is not None:
        ended = _ended(out.model_copy(update={"exit_code": exit_code}), reader)
        if over:
            _keep_summary(job_id, ended)
        if ended.ok or over:
            return ended
    out.tmux_session = job.tmux_session if in_tmux else None
    out.detail = reader.progress(out.output_path)
    return out


def _over(job: Job) -> bool:
    """True once nothing of `job` runs: no run holds its lock, and its own program in
    tmux, if it has one, has ended. Its exit code and all its output are written by then."""
    if job.tmux_session and TmuxSession(name=job.tmux_session).running(job.tmux_pane):
        return False
    return not _held(job.id)


def follow(
    job_id: str,
    on_event: Callable[[dict[str, Any]], None],
    *,
    on_job: Callable[[str], None] | None = None,
) -> AskResult:
    """Pass each event of `job_id`'s output to `on_event`, from the first, as it is
    written, until the job is over; then return its result. `on_job` is given the
    job's id first, once it is known to exist."""
    job = load(job_id)
    if job is None:
        return result(job_id)  # which says it is unknown
    if on_job is not None:
        on_job(job_id)
    reader = FORMATS[output_format(job.output)]
    path = _dir(job_id) / "out.jsonl"
    read, rest = 0, b""
    while True:
        # Asked before the read: a job over by then has all of its output in the file,
        # while one still running may write more, even after its exit code.
        over = _over(job)
        try:
            with path.open("rb") as output:
                output.seek(read)
                chunk = output.read()
        except OSError:
            chunk = b""  # not written yet, or gone: there is nothing to pass on
        read += len(chunk)
        # Split before decoding, so a character cut in two by a read is decoded whole.
        *lines, rest = (rest + chunk).split(b"\n")
        if over and rest:
            lines.append(rest)  # the last line, with no newline after it
        for line in lines:
            if (event := reader.event(line.decode(errors="replace"))) is not None:
                on_event(event)
        if over:
            return result(job_id)
        time.sleep(FOLLOW_INTERVAL)


def _ended(out: AskResult, reader: OutputFormat) -> AskResult:
    """`out` filled in from the output of a job that has written its exit code."""
    reader.finish(out.output_path, out)
    out.state = "done" if out.ok else "failed"
    if not out.ok:
        out.detail = (
            _tail(out.output_path.parent / "err.log") or f"exit code {out.exit_code}, no answer"
        )
    return out


def _ids() -> list[str]:
    """Every job that has a folder, in no particular order."""
    try:
        return [p.name for p in jobs_dir().iterdir() if (p / "job.json").exists()]
    except OSError:
        return []


def listing(limit: int = 20) -> JobList:
    """The most recent jobs, newest first."""
    found = []
    for job_id in _ids():
        try:
            found.append(result(job_id))
        except LlmctlError:
            continue
    found.sort(key=lambda r: r.started_at, reverse=True)
    return JobList(jobs=found[:limit])


def busy_warnings(url: str) -> list[str]:
    """A warning naming the jobs still running on the server at `url`, if there are any."""
    others = []
    for job_id in sorted(_ids()):
        job = load(job_id)
        if job is None or job.url != url:
            continue  # another server's, or from before jobs recorded theirs
        try:
            current = result(job_id)
        except Exception:
            continue  # a warning must never stop the ask, whatever another job's files hold
        if current.state == "running":
            others.append(f"{job_id} ({job.harness})")
    if not others:
        return []
    named = f"job {others[0]} is" if len(others) == 1 else f"jobs {', '.join(others)} are"
    # The server may not be one llmctl started, so its slots are not known.
    return [
        f"{named} still running on this server, so all of them run slower: jobs that share "
        "a slot (a server llmctl starts has one unless --parallel or the model's parallel "
        "setting gives it more) take turns, and each turn re-evaluates the prompt another "
        "job's turn pushed out of the cache"
    ]


def _boot() -> Boot | None:
    """This machine and its boot, or None where they cannot be read (not Linux)."""
    try:
        machine = Path("/etc/machine-id").read_text().strip()
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None
    return Boot(machine=machine, id=boot_id) if machine and boot_id else None


def _stopped(job_id: str) -> bool:
    """True if a job read as lost has surely stopped, so prune may remove it.

    A detached job also reads as lost when this process's tmux client asks
    another server than the one holding its session (another socket, a private
    /tmp, no tmux on PATH). Only that same server answering without the session
    shows the job has stopped, or the machine it started on having booted since,
    as seen from that same machine; otherwise it is kept.
    """
    job = load(job_id)
    if job is None:
        return False
    if not job.tmux_session:
        return True  # a foreground job: it holds no lock, so nothing of it runs
    now = _boot()
    if job.boot and now and job.boot.machine == now.machine and job.boot.id != now.id:
        return True  # nothing outlives a reboot
    return job.tmux_server is not None and TmuxSession(name=job.tmux_session).missing_from(
        job.tmux_server
    )


def prune(older_than: timedelta) -> JobPrune:
    """Remove the folders of finished jobs started more than `older_than` ago."""
    before = datetime.now(UTC) - older_than
    removed = []
    for job_id in _ids():
        try:
            current = result(job_id)
        except LlmctlError:
            continue
        started = current.started_at
        try:
            if started.tzinfo is None:
                started = started.astimezone()  # written without a zone: take it as local time
            if current.state == "running" or started >= before:
                continue
        except (ValueError, OverflowError):
            continue  # a start time out of range (hand-written): kept rather than guessed
        if current.state == "lost" and not _stopped(job_id):
            continue
        try:
            shutil.rmtree(_dir(job_id))
        except OSError:
            continue  # left for the next prune; the rest still go
        removed.append(job_id)
    return JobPrune(removed=sorted(removed), before=before)


def cancel(job_id: str) -> AskResult:
    """Stop a detached job that is still running."""
    job = load(job_id)
    if job is None:
        raise LlmctlError(
            f"unknown job '{job_id}'",
            code=ErrorCode.JOB_NOT_FOUND,
            hint="see 'llmctl harness jobs'",
        )
    if job.tmux_session:
        TmuxSession(name=job.tmux_session).kill()
    return result(job_id)
