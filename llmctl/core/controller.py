"""The server's lifecycle: start it detached in tmux, watch it, stop it.

Two files in the state directory back this up: `server.json` records what was
started (so `restart` and `status` know), and `server.log` is llama-server's
own log, which outlives the tmux session when the server crashes.
"""

from __future__ import annotations

import os
import re
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from . import gpu, server
from .config import Config, state_dir
from .errors import ErrorCode
from .models import (
    LlmctlError,
    LogTail,
    Resources,
    RouterModel,
    RouterPlan,
    ServePlan,
    ServerStatus,
    StartResult,
    StopResult,
)
from .tmux import SessionExists, TmuxError, TmuxSession

START_TIMEOUT = 600.0
STOP_TIMEOUT = 30.0
# Another program holding at least this much VRAM is worth a warning at start.
VRAM_WARN_MIB = 500

# llama-server colours its log even in the file; strip that when reading it back.
ANSI = re.compile(r"\x1b\[[0-9;]*m")


class Record(BaseModel):
    """What is (or was last) running."""

    plan: ServePlan | RouterPlan
    started_at: datetime


def check_files(plan: ServePlan | RouterPlan, model_label: str = "model file") -> None:
    """Refuse a plan whose llama-server or model files are missing."""
    if not os.path.exists(plan.command[0]):
        raise LlmctlError(
            f"llama-server not found: {plan.command[0]}", code=ErrorCode.SERVER_NOT_FOUND
        )
    if isinstance(plan, ServePlan):
        if not os.path.exists(plan.file):
            raise LlmctlError(
                f"{model_label} not found: {plan.file}", code=ErrorCode.FILE_NOT_FOUND
            )
        return
    for model in plan.models:
        if not os.path.exists(model.file):
            raise LlmctlError(
                f"{model_label} of '{model.name}' not found: {model.file}",
                code=ErrorCode.FILE_NOT_FOUND,
                hint="'llmctl model prune' drops the models whose file is gone",
            )


def write_presets(plan: RouterPlan) -> None:
    plan.presets_file.parent.mkdir(parents=True, exist_ok=True)
    plan.presets_file.write_text(plan.presets)


class Controller:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.session = TmuxSession(name=cfg.session)
        self.state_file = state_dir() / "server.json"
        self.log_path = state_dir() / "server.log"

    # ---------------------------------------------------------- record

    def record(self) -> Record | None:
        try:
            return Record.model_validate_json(self.state_file.read_text())
        except (OSError, ValueError):
            return None

    def _write_record(self, plan: ServePlan | RouterPlan) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        record = Record(plan=plan, started_at=datetime.now(UTC))
        self.state_file.write_text(record.model_dump_json(indent=2))

    # ---------------------------------------------------------- status

    def status(self, host: str | None = None, port: int | None = None) -> ServerStatus:
        record = self.record() if self.session.exists() else None
        if record is None:
            # Nothing of ours is up; report whatever else answers on the port.
            url = f"http://{host or self.cfg.host}:{port or self.cfg.port}"
            probe = server.probe(url)
            if probe is None:
                return ServerStatus(state="stopped", url=url)
            return ServerStatus(
                state="running", url=url, file=probe.model, ctx=probe.ctx, models=probe.models
            )

        plan = record.plan
        probe = server.probe(plan.url)
        if isinstance(plan, RouterPlan):
            # Until the router lists its models, the plan's are shown, with no state.
            models = (probe.models if probe else None) or [
                RouterModel(name=model.name) for model in plan.models
            ]
            return ServerStatus(
                state="running" if probe else "loading",
                managed=True,
                url=plan.url,
                session=self.session.name,
                started_at=record.started_at,
                uptime_seconds=round((datetime.now(UTC) - record.started_at).total_seconds(), 1),
                log_path=self.log_path,
                resources=self.resources(),
                models=models,
            )
        # The server reports the context of one slot, which is the whole with one slot.
        reported = probe.ctx if probe else None
        # With ctx 0 the model sets the context, and the plan states no share of it.
        slot_ctx = (reported or plan.slot_ctx) if plan.ctx else None
        return ServerStatus(
            state="running" if probe else "loading",
            managed=True,
            url=plan.url,
            session=self.session.name,
            model=plan.model,
            file=str(plan.file),
            ctx=(reported or plan.ctx) if plan.parallel == 1 else plan.ctx,
            parallel=plan.parallel,
            slot_ctx=slot_ctx,
            started_at=record.started_at,
            uptime_seconds=round((datetime.now(UTC) - record.started_at).total_seconds(), 1),
            log_path=self.log_path,
            resources=self.resources(),
        )

    def resources(self) -> Resources | None:
        """Memory the managed server holds, and who else is on the GPU."""
        pid = self.session.pid()
        if pid is None:
            return None
        # A router holds no model itself: the servers it starts for its models do.
        family = gpu.family(pid)
        result = Resources(ram_mib=gpu.total_rss_mib(family))
        card = gpu.info()
        if card is not None:
            result.gpu_used_mib, result.gpu_total_mib = card.used_mib, card.total_mib
            result.gpus = card.cards
            mine = [p for p in card.processes if p.pid in family]
            result.vram_mib = sum(p.vram_mib for p in mine) if mine else None
            result.others = [p for p in card.processes if p not in mine]
        return result

    # ----------------------------------------------------------- start

    @staticmethod
    def _already_running() -> LlmctlError:
        return LlmctlError(
            "a server is already running",
            code=ErrorCode.ALREADY_RUNNING,
            hint="use 'llmctl restart' or 'llmctl stop'",
        )

    def start(
        self, plan: ServePlan | RouterPlan, *, wait: bool = True, timeout: float = START_TIMEOUT
    ) -> StartResult:
        """Launch `plan` detached. Refuses if anything is already up."""
        check_files(plan)
        if self.session.exists():
            raise self._already_running()
        if server.probe(plan.url) is not None:
            raise LlmctlError(
                f"something else is already serving on port {plan.port}",
                code=ErrorCode.PORT_IN_USE,
            )

        warnings = []
        card = gpu.info()
        for other in card.processes if card else []:
            if other.vram_mib >= VRAM_WARN_MIB:
                warnings.append(
                    f"{other.name} is holding {other.vram_mib / 1024:.1f} GB of VRAM, "
                    "so less of the model fits on the GPU and it will run slower"
                )

        if isinstance(plan, RouterPlan):
            write_presets(plan)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.log_path.exists():
            self.log_path.replace(self.log_path.with_suffix(".log.1"))
        command = [*plan.command, "--log-file", str(self.log_path)]
        try:
            self.session.create(command)
        except SessionExists as exc:  # another start won the race since the check above
            raise self._already_running() from exc
        except TmuxError as exc:
            raise LlmctlError(str(exc), code=ErrorCode.TMUX_FAILED) from exc
        self._write_record(plan)

        result = StartResult(
            state="loading",
            plan=plan,
            session=self.session.name,
            log_path=self.log_path,
            warnings=warnings,
        )
        if not wait:
            return result

        began = time.monotonic()
        while time.monotonic() - began < timeout:
            if server.probe(plan.url) is not None:
                result.state = "running"
                result.load_seconds = round(time.monotonic() - began, 1)
                return result
            if not self.session.exists():  # the server exited: it failed to load
                result.state = "failed"
                result.log_tail = self.logs(20).lines
                self.state_file.unlink(missing_ok=True)
                return result
            time.sleep(0.5)
        return result  # still loading after the timeout; left running

    # ------------------------------------------------------------ stop

    def stop(self, timeout: float = STOP_TIMEOUT) -> StopResult:
        record = self.record()
        if not self.session.exists():
            self.state_file.unlink(missing_ok=True)
            return StopResult(was_running=False)

        model = record.plan.model if record and isinstance(record.plan, ServePlan) else None
        result = StopResult(was_running=True, model=model)
        self.session.interrupt()
        began = time.monotonic()
        while self.session.exists() and time.monotonic() - began < timeout:
            time.sleep(0.25)
        if self.session.exists():
            self.session.kill()
            result.forced = True
        self.state_file.unlink(missing_ok=True)
        return result

    # ------------------------------------------------------------ logs

    def logs(self, lines: int = 50) -> LogTail:
        path: Path = self.log_path
        try:
            with path.open(errors="replace") as handle:
                tail = [ANSI.sub("", line.rstrip("\n")) for line in deque(handle, maxlen=lines)]
        except OSError:
            tail = []
        return LogTail(path=path, lines=tail)
