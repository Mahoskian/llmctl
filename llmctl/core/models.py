"""What commands return. Every command's `run()` hands back one of these; the
command line then prints it as JSON (`--json`) or passes it to `ui`."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, field_validator

from .errors import ErrorCode

# Re-exported: commands and core modules have always imported it from here.
from .errors import LlmctlError as LlmctlError

# stopped: nothing is up.   loading: session is up, server not answering yet.
# running: answering health checks.   failed: it started and then died.
State = Literal["stopped", "loading", "running", "failed"]


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str
    # What to do about it; null when there is nothing to add.
    hint: str | None

    @field_validator("message", "hint")
    @classmethod
    def _encodable(cls, text: str | None) -> str | None:
        # Arguments and paths that are not UTF-8 arrive as lone surrogates, which JSON
        # cannot hold: write such a byte as \xff instead of failing to print the error.
        if text is None:
            return None
        try:
            return text.encode("utf-8", "surrogateescape").decode("utf-8", "backslashreplace")
        except UnicodeEncodeError:  # a surrogate not made from a byte, e.g. read from JSON
            return text.encode("utf-8", "backslashreplace").decode("utf-8")


class ErrorDocument(BaseModel):
    """What a failing command prints under `--json`, in place of its result."""

    error: ErrorDetail

    @classmethod
    def of(cls, error: LlmctlError) -> ErrorDocument:
        return cls(error=ErrorDetail(code=error.code, message=error.message, hint=error.hint))


class ModelInfo(BaseModel):
    name: str
    ctx: int
    file: Path
    exists: bool
    size_bytes: int | None = None


class ModelList(BaseModel):
    config_path: Path
    models: list[ModelInfo]


class ServePlan(BaseModel):
    """Everything needed to launch a server: recorded at start, reused by restart."""

    model: str
    file: Path
    ctx: int
    host: str
    port: int
    headroom: int
    vision: bool
    # Defaulted so the record of a server started before slots were a setting still loads:
    # that server was given one. A record below 1 fails to load like any unreadable one.
    parallel: int = Field(default=1, ge=1)
    command: list[str]

    @computed_field
    @property
    def slot_ctx(self) -> int | None:
        """The context each slot gets: llama-server divides `ctx` between the slots. None
        for ctx 0, which leaves the context to the model and so is not known here, and for
        a ctx below 0, which has no share to give."""
        return self.ctx // self.parallel if self.ctx > 0 else None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class RoutedModel(BaseModel):
    """One model a router can load, as its preset in the presets file sets it up."""

    name: str
    file: Path
    ctx: int
    parallel: int
    vision: bool

    @computed_field
    @property
    def slot_ctx(self) -> int | None:
        """The context each slot gets, as in a plan of one model."""
        return self.ctx // self.parallel if self.ctx > 0 else None


class RouterPlan(BaseModel):
    """Everything needed to launch llama-server as a router, which loads the models of
    its presets file on demand: recorded at start, reused by restart."""

    mode: Literal["router"] = "router"
    models: list[RoutedModel]
    # The presets file, and the text written to it at each start.
    presets_file: Path
    presets: str
    host: str
    port: int
    headroom: int
    vision: bool
    command: list[str]

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class GpuProcess(BaseModel):
    pid: int
    name: str
    # Over every card the process is on.
    vram_mib: int


class GpuCard(BaseModel):
    """One NVIDIA card's memory, as nvidia-smi numbers it."""

    index: int
    name: str
    used_mib: int
    total_mib: int


class GpuInfo(BaseModel):
    """Every NVIDIA card, and the programs holding memory on them."""

    cards: list[GpuCard]
    processes: list[GpuProcess] = Field(default_factory=list)

    @property
    def used_mib(self) -> int:
        return sum(card.used_mib for card in self.cards)

    @property
    def total_mib(self) -> int:
        return sum(card.total_mib for card in self.cards)


class Resources(BaseModel):
    """What the server is using right now, and what it shares the GPU with."""

    ram_mib: int | None = None
    vram_mib: int | None = None
    # Totals over every card; each card is in `gpus`.
    gpu_used_mib: int | None = None
    gpu_total_mib: int | None = None
    gpus: list[GpuCard] = Field(default_factory=list)
    # Other programs holding VRAM: every MiB here is one the model cannot use.
    others: list[GpuProcess] = Field(default_factory=list)


class RouterModel(BaseModel):
    """A model a router can serve, as the router lists it."""

    name: str
    # The router's word for it: loaded, loading, unloaded, sleeping, downloading, and so
    # on. Null while the router does not answer.
    state: str | None = None
    # Set when its last load failed: the exit code of the server that tried to load it.
    exit_code: int | None = None


class ServerStatus(BaseModel):
    state: State
    # True when the server is the one llmctl started in its tmux session.
    managed: bool = False
    url: str
    session: str | None = None
    model: str | None = None
    file: str | None = None
    ctx: int | None = None
    # Slots, and the context each gets; null for a server llmctl did not start.
    parallel: int | None = None
    slot_ctx: int | None = None
    started_at: datetime | None = None
    uptime_seconds: float | None = None
    log_path: Path | None = None
    resources: Resources | None = None
    # Every model a router can serve, with its state; left out for a server of one model.
    models: list[RouterModel] | None = Field(default=None, exclude_if=lambda value: value is None)


class StartResult(BaseModel):
    state: State
    plan: ServePlan | RouterPlan
    session: str
    log_path: Path
    load_seconds: float | None = None
    # Things worth knowing before a long run, e.g. another program holding VRAM.
    warnings: list[str] = Field(default_factory=list)
    # Last lines of the log, filled in when the server did not come up.
    log_tail: list[str] = Field(default_factory=list)


class StopResult(BaseModel):
    was_running: bool
    forced: bool = False
    model: str | None = None


class LogTail(BaseModel):
    path: Path
    lines: list[str]


class ToolCheck(BaseModel):
    """Did the model answer a tool-using prompt with a well-formed tool call."""

    ok: bool
    detail: str
    tool: str | None = None
    arguments: dict | None = None
    content: str | None = None
    seconds: float | None = None


class BenchResult(BaseModel):
    at: datetime
    model: str
    file: str
    ctx: int
    load_seconds: float | None = None
    gen_tokens_per_s: float | None = None
    gen_tokens: int | None = None
    prompt_tokens_per_s: float | None = None
    prompt_tokens: int | None = None
    ram_mib: int | None = None
    vram_mib: int | None = None
    other_vram_mib: int | None = None
    gpu_layers: int | None = None
    total_layers: int | None = None
    tool_call_ok: bool | None = None
    tool_call_detail: str | None = None


class BenchHistory(BaseModel):
    path: Path
    results: list[BenchResult]


class HarnessEnv(BaseModel):
    """Environment variables that point an OpenAI-compatible tool at the server."""

    url: str
    model: str
    variables: dict[str, str]


class ScanEntry(BaseModel):
    file: Path
    size_bytes: int
    name: str
    mmproj: Path | None = None
    configured: bool = False
    added: bool = False


class ScanResult(BaseModel):
    directory: Path
    entries: list[ScanEntry]


class AddResult(BaseModel):
    name: str
    file: Path
    ctx: int
    mmproj: Path | None = None
    config_path: Path


class RemoveResult(BaseModel):
    name: str
    file: Path
    config_path: Path
    # Files deleted from disk (only with delete_files) and the space that freed.
    deleted: list[Path] = Field(default_factory=list)
    freed_bytes: int = 0


class PruneResult(BaseModel):
    """Entries dropped because their model file no longer exists."""

    removed: list[str]
    config_path: Path


class HarnessInfo(BaseModel):
    name: str
    command: list[str]
    installed: bool
    # Built in to llmctl, as opposed to defined in the config file.
    builtin: bool = False
    # The tmux session it is open in, when it is.
    session: str | None = None


class HarnessList(BaseModel):
    harnesses: list[HarnessInfo]


class HarnessSession(BaseModel):
    """A harness open in tmux."""

    name: str
    session: str
    command: list[str]
    cwd: str
    # False when the session was already open and was only attached to.
    created: bool


class HarnessStop(BaseModel):
    name: str
    session: str
    was_running: bool


class HarnessChange(BaseModel):
    """Harnesses added to or removed from the config."""

    names: list[str]
    config_path: Path


# running: still working.   done: finished and answered.   failed: it ended
# without a usable answer.   lost: no output and no process -- it was killed.
JobState = Literal["running", "done", "failed", "lost"]


class AskResult(BaseModel):
    """One task handed to a harness: where it stands and what it said."""

    job: str
    harness: str
    state: JobState
    ok: bool = False
    answer: str | None = None
    # Pass to `ask --resume` (or just the job id) to continue this conversation.
    session_id: str | None = None
    prompt: str
    cwd: str
    approval: str | None = None
    worktree: str | None = None
    started_at: datetime
    seconds: float | None = None
    turns: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Tool calls the harness refused under the approval mode.
    denials: list[str] = Field(default_factory=list)
    exit_code: int | None = None
    # While running: how far it has got. When failed: why.
    detail: str | None = None
    # The tmux session a detached job runs in, while it runs.
    tmux_session: str | None = None
    output_path: Path
    # Set by `ask` only, as the job starts: e.g. another job still running on its server.
    warnings: list[str] = Field(default_factory=list)


class StreamJob(BaseModel):
    """The first line of `harness ask --stream` or `harness result --follow`: the job it
    follows, so a reader can cancel it or follow it again."""

    job: str


class StreamEvent(BaseModel):
    """A line of `harness ask --stream` or `harness result --follow`: one event of the
    harness's output, as it was written. Stream-json events are as the harness printed
    them; a text harness's output comes as {"type": "text", "text": <one line>}."""

    event: dict[str, Any]


class StreamResult(BaseModel):
    """The last line of such a stream: the task's result, once it is over."""

    result: AskResult


class JobList(BaseModel):
    jobs: list[AskResult]


class JobPrune(BaseModel):
    """Finished jobs whose folders were removed; running jobs are never removed."""

    removed: list[str]
    # Only finished jobs started before this were removed.
    before: datetime


class ExitCodeInfo(BaseModel):
    code: int
    name: str
    meaning: str


class StreamSchema(BaseModel):
    """What a command prints with an option that makes it stream: one JSON document per
    line, each matching `line`: the first names the job, the last is its result; a
    failure ends it with the error document on one line instead."""

    option: str
    line: dict[str, Any]


class SchemaDocument(BaseModel):
    """What `llmctl schema` prints: the machine interface of every command."""

    version: str
    # Command path ("model list") -> JSON schema of what it prints under --json on success;
    # null for a command that has no --json.
    commands: dict[str, dict[str, Any] | None]
    # Command path -> what it prints with its streaming option instead (`harness ask
    # --stream`); only the commands that have one are listed.
    streams: dict[str, StreamSchema]
    # JSON schema of the error document a failing command prints under --json instead.
    error: dict[str, Any]
    # Each error code -> the exit code it ends the program with.
    error_codes: dict[str, int]
    exit_codes: list[ExitCodeInfo]
