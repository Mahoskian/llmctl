"""The failures llmctl reports, and the exit code each one ends the program with.

Every `LlmctlError` carries a stable code from `ErrorCode`, so a program can
tell failures apart without matching on the message. The code's class decides
the exit code, and `ExitCode` says what each class means; this is the one place
all of it is defined.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from functools import partial


class ExitCode(IntEnum):
    """An exit code other than 0, with what it means to the caller."""

    meaning: str

    def __new__(cls, value: int, meaning: str) -> ExitCode:
        member = int.__new__(cls, value)
        member._value_ = value
        member.meaning = meaning
        return member

    FAILED = 1, "the operation ran and failed"
    USAGE = (
        2,
        "usage: it never ran; a bad option or argument (typer's own errors), a bad value, "
        "or something the harness cannot do",
    )
    NOT_FOUND = 3, "not found: a model, harness, job or file"
    WRONG_STATE = 4, "wrong state: something is already running, or nothing is"
    ENVIRONMENT = 5, "environment or config: tmux, llama-server, a program or the config file"


class ErrorCode(StrEnum):
    """A stable name for one kind of failure; its value is what programs see."""

    exit_code: ExitCode

    def __new__(cls, value: str, exit_code: ExitCode) -> ErrorCode:
        member = str.__new__(cls, value)
        member._value_ = value
        member.exit_code = exit_code
        return member

    # 1: the operation ran and failed
    START_FAILED = "start_failed", ExitCode.FAILED
    REQUEST_FAILED = "request_failed", ExitCode.FAILED

    # 2: usage; it never ran, like typer's own usage errors
    INVALID_ARGUMENT = "invalid_argument", ExitCode.USAGE
    UNSUPPORTED = "unsupported", ExitCode.USAGE

    # 3: not found
    MODEL_NOT_FOUND = "model_not_found", ExitCode.NOT_FOUND
    HARNESS_NOT_FOUND = "harness_not_found", ExitCode.NOT_FOUND
    JOB_NOT_FOUND = "job_not_found", ExitCode.NOT_FOUND
    FILE_NOT_FOUND = "file_not_found", ExitCode.NOT_FOUND

    # 4: wrong state
    ALREADY_RUNNING = "already_running", ExitCode.WRONG_STATE
    NOT_RUNNING = "not_running", ExitCode.WRONG_STATE
    STILL_LOADING = "still_loading", ExitCode.WRONG_STATE
    MODEL_RUNNING = "model_running", ExitCode.WRONG_STATE
    PORT_IN_USE = "port_in_use", ExitCode.WRONG_STATE
    ALREADY_EXISTS = "already_exists", ExitCode.WRONG_STATE
    NO_CONVERSATION = "no_conversation", ExitCode.WRONG_STATE

    # 5: environment or config
    SERVER_NOT_FOUND = "server_not_found", ExitCode.ENVIRONMENT
    COMMAND_NOT_FOUND = "command_not_found", ExitCode.ENVIRONMENT
    TMUX_FAILED = "tmux_failed", ExitCode.ENVIRONMENT
    BAD_CONFIG = "bad_config", ExitCode.ENVIRONMENT


class LlmctlError(Exception):
    """A failure the user can act on. Shown as one line, never a traceback."""

    def __init__(self, message: str, *, code: ErrorCode, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.hint = hint

    def __reduce__(self):
        # Exception rebuilds from args alone, which lacks the keyword-only code: pickle and
        # copy would fail, and so would raising one across a process pool.
        return partial(type(self), code=self.code, hint=self.hint), (self.message,)
