"""Fixtures: an isolated config, a stand-in llama-server, and a check of --json output.

The stand-in is a real process that tmux launches, so the lifecycle tests
exercise the same path as production: session, log file, health checks.

Every result and error document a test has a command print under --json, and
every line it has one print in a stream, is checked against `llmctl schema`, so
the schema is tested by every command the suite runs, including ones added later.
"""

from __future__ import annotations

import importlib
import json
import os
import pkgutil
import socket
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest
import typer.rich_utils

# Newer typer vendors click and exposes no public way to the running command's context;
# older typer, which pyproject.toml still allows, runs on click itself.
try:
    from typer._click.globals import get_current_context
except ImportError:
    from click import get_current_context

import llmctl.commands
from llmctl import cli
from llmctl.commands import schema
from llmctl.core.models import ErrorDocument
from llmctl.ui import console

SAMPLE_CONFIG = """\
# A config with a few models, as a user's might look.

server = "~/llama.cpp/build/bin/llama-server"
host = "127.0.0.1"
port = 8080

# Name of the tmux session the server runs in.
session = "llmctl"

# VRAM (MiB) llama-server leaves free when it decides how much of a model goes
# on the GPU. Too little and a long prompt can crash the server mid-run.
headroom = 1024

[models.inkling]
file = "~/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q6_K.gguf"
mmproj = "~/models/Inkling-2-Mini-GGUF/mmproj-Inkling-2-Mini-BF16.gguf"
ctx = 131072
# --no-op-offload: without it this model reserves ~13 GB of VRAM as scratch space.
args = ["--no-op-offload", "--temp", "1.0"]

[models.qwen]
file = "~/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q6_K.gguf"
mmproj = "~/models/Qwen3.8-27B-GGUF/mmproj-Qwen3.8-27B-BF16.gguf"
ctx = 65536
# 8-bit context cache: about half the VRAM, so more layers fit on the GPU.
args = ["-ctk", "q8_0", "-ctv", "q8_0"]

[models.qwen-q4]
file = "~/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf"
mmproj = "~/models/Qwen3.8-27B-GGUF/mmproj-Qwen3.8-27B-BF16.gguf"
ctx = 65536
args = ["-ctk", "q8_0", "-ctv", "q8_0"]
"""

FAKE_SERVER = '''#!{python}
"""Pretends to be llama-server: answers /health and /props, or crashes on --crash.

On --deaf it ignores SIGINT, so only killing its session stops it. Given no -m it is a
router of the models in its --models-preset file, each loaded by the first request
that names it, answering as llama-server's router does."""
import json, signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

args = sys.argv[1:]
value = lambda flag: args[args.index(flag) + 1]
log = open(value("--log-file"), "a")
router = "-m" not in args
# Name -> state, in the file's order: "unloaded" until a request names it.
models = {{}}
if router:
    for line in open(value("--models-preset")):
        if line.startswith("["):
            models[line.strip()[1:-1]] = "unloaded"
if "--crash" in args:
    log.write("loading model\\nCUDA error: out of memory\\n")
    log.close()
    sys.exit(1)
if "--deaf" in args:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
log.write("I load_tensors: offloaded 10/20 layers to GPU\\n")
log.write("\\x1b[32mI \\x1b[0mserver is listening\\n")
log.flush()


class Handler(BaseHTTPRequestHandler):
    def answer(self, body, code=200):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if router and path in ("/models", "/v1/models"):
            listed = [{{"id": n, "status": {{"value": s}}}} for n, s in models.items()]
            return self.answer({{"data": listed, "object": "list"}})
        if router and path == "/props" and not parse_qs(urlsplit(self.path).query):
            return self.answer({{
                "role": "router",
                "model_alias": "llama-server",
                "model_path": "none",
                "default_generation_settings": {{"params": {{}}, "n_ctx": 0}},
            }})
        if self.path == "/health":
            body = {{"status": "ok"}}
        elif self.path == "/v1/models":
            body = {{"data": [{{"id": "fake-model"}}]}}
        else:
            # As llama-server does: the context it reports is one slot's share, rounded up
            # to a multiple of 256, and -c 0 stands for the context the model was trained with.
            slots = int(value("--parallel"))
            ctx = int(value("-c")) or 8192
            share = (ctx // slots + 255) // 256 * 256
            body = {{
                "model_path": value("-m"),
                "default_generation_settings": {{"n_ctx": share}},
                "total_slots": slots,
            }}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if router:
            name = request.get("model", "")
            if name not in models:
                why = f"model '{{name}}' not found" if name else "model name is missing"
                return self.answer({{"error": {{"code": 400, "message": why}}}}, 400)
            models[name] = "loaded"
        if "tools" in request and "--no-tools" not in args:
            arguments = json.dumps({{"path": "/etc/hostname"}})
            call = {{"function": {{"name": "read_file", "arguments": arguments}}}}
            message = {{"role": "assistant", "content": None, "tool_calls": [call]}}
        else:
            message = {{"role": "assistant", "content": "I cannot do that."}}
        body = {{
            "choices": [{{"message": message}}],
            "timings": {{
                "predicted_n": 10,
                "predicted_per_second": 20.04,
                "prompt_n": 6000,
                "prompt_per_second": 300.4,
            }},
        }}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


try:
    HTTPServer((value("--host"), int(value("--port"))), Handler).serve_forever()
except KeyboardInterrupt:
    pass
'''


FAKE_HARNESS = '''#!{python}
"""Pretends to be a headless agent harness: prints stream-json events."""
import json, os, sys, time

args = sys.argv[1:]
prompt = args[-1]
value = lambda flag: args[args.index(flag) + 1] if flag in args else None
session = value("--session-id") or value("--resume")
emit = lambda event: print(json.dumps(event), flush=True)
say = lambda text: emit(
    {{"type": "assistant", "message": {{"content": [{{"type": "text", "text": text}}]}}}}
)

emit({{"type": "system", "subtype": "init", "session_id": session}})
if "SLOW" in prompt:
    say("thinking")
    time.sleep(30)
if prompt.startswith("WAIT "):  # until the file named after it exists
    say("waiting")
    while not os.path.exists(prompt[5:]):
        time.sleep(0.05)
if "CRASH" in prompt:
    print("model server went away", file=sys.stderr)
    sys.exit(3)
say("working")
answer = "|".join([
    prompt,
    "resumed" if value("--resume") else "new",
    value("--approval-mode") or "",
    value("--worktree") or "",
    os.environ.get("OPENAI_BASE_URL", ""),
    os.getcwd(),
])
emit({{
    "type": "result",
    "subtype": "success",
    "is_error": "ERROR" in prompt,
    "session_id": session,
    "result": answer,
    "num_turns": 2,
    "duration_ms": 1500,
    "usage": {{"input_tokens": 9000, "output_tokens": 40}},
    "permission_denials": [{{"tool_name": "run_shell_command"}}] if "DENY" in prompt else [],
}})
'''


def schema_problem(
    document: dict, path: str | None, text: str, *, stream: bool = False
) -> str | None:
    """Why `text`, printed by command `path` under --json, or as a line of its stream,
    does not match the schema `document`; None when it does. A None path means an
    error document."""
    if path is None:
        expected = document["error"]
    elif stream:
        if path not in document["streams"]:
            return f"'{path}' printed a stream line but declares no stream"
        expected = document["streams"][path]["line"]
    elif path not in document["commands"]:
        return f"'{path}' printed a result under --json but is not in the schema"
    elif (expected := document["commands"][path]) is None:
        return f"'{path}' printed a result under --json but its schema is null"
    try:
        jsonschema.Draft202012Validator(expected).validate(json.loads(text))
    except jsonschema.ValidationError as error:
        return f"'{path or 'error document'}' does not match the schema: {error.message}"
    return None


@pytest.fixture(scope="session")
def machine_interface() -> dict:
    """What `llmctl schema` prints, as a program reads it."""
    return json.loads(schema.run().model_dump_json())


def _command_path() -> str | None:
    """The running command's path below the root, e.g. "model list"; None outside one."""
    names = []
    context = get_current_context(silent=True)
    if context is None:  # a test that called a typer wrapper as a plain function
        return None
    while context.parent is not None:
        names.append(context.info_name)
        context = context.parent
    return " ".join(reversed(names))


@pytest.fixture(autouse=True)
def json_output_matches_the_schema(monkeypatch, machine_interface):
    """Yields the (command path, model name) of each result and stream line it checked."""
    problems: list[str] = []
    checked: list[tuple[str, str]] = []

    def checked_emit(result, as_json, render):
        if as_json and (path := _command_path()) is not None:
            text = result.model_dump_json()  # as console.emit writes it, less the indent
            if problem := schema_problem(machine_interface, path, text):
                problems.append(problem)
            checked.append((path, type(result).__name__))
        console.emit(result, as_json, render)

    def checked_emit_line(line):
        if (path := _command_path()) is not None:
            text = line.model_dump_json()
            if problem := schema_problem(machine_interface, path, text, stream=True):
                problems.append(problem)
            checked.append((path, type(line).__name__))
        console.emit_line(line)

    def checked_fail(error, as_json=False):
        if as_json or console.stream_requested:
            text = ErrorDocument.of(error).model_dump_json()
            if problem := schema_problem(machine_interface, None, text):
                problems.append(problem)
        console.fail(error, as_json=as_json)

    # Each command module imported emit by name, so it is replaced where it is looked up.
    for info in pkgutil.iter_modules(llmctl.commands.__path__):
        module = importlib.import_module(f"llmctl.commands.{info.name}")
        if getattr(module, "emit", None) is console.emit:
            monkeypatch.setattr(module, "emit", checked_emit)
        if getattr(module, "emit_line", None) is console.emit_line:
            monkeypatch.setattr(module, "emit_line", checked_emit_line)
    monkeypatch.setattr(cli, "fail", checked_fail)
    yield checked
    assert problems == []


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    """Each test gets its own config and state, never the real ones."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("LLMCTL_SERVER", raising=False)
    cfg_dir = tmp_path / "config" / "llmctl"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.toml").write_text(SAMPLE_CONFIG)


@pytest.fixture(autouse=True)
def plain_typer_output(monkeypatch):
    """Typer's own usage errors and help come out without colour, as in a plain terminal.

    Typer forces colour when GITHUB_ACTIONS, FORCE_COLOR or PY_COLORS is set, and the
    colour codes then split a looked-for phrase such as '--limit' on a CI runner only.
    """
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)


@pytest.fixture
def fake(tmp_path: Path, request):
    """A config whose server is the stand-in, in its own tmux session."""
    binary = tmp_path / "fake-llama-server"
    binary.write_text(FAKE_SERVER.format(python=sys.executable))
    binary.chmod(0o755)
    agent = tmp_path / "fake-agent"
    agent.write_text(FAKE_HARNESS.format(python=sys.executable))
    agent.chmod(0o755)
    model = tmp_path / "model.gguf"
    model.write_text("not a real model")
    session = f"llmctl-test-{os.getpid()}-{abs(hash(request.node.name)) % 10**6}"
    port = _free_port()

    cfg_dir = tmp_path / "config" / "llmctl"
    (cfg_dir / "config.toml").write_text(
        f"""
server = "{binary}"
port = {port}
session = "{session}"

[models.good]
file = "{model}"
ctx = 4096

[models.broken]
file = "{model}"
args = ["--crash"]

[models.mute]
file = "{model}"
args = ["--no-tools"]

[models.deaf]
file = "{model}"
args = ["--deaf"]

[harnesses.agent]
command = ["{agent}", "--url", "{{url}}"]
ask = ["--approval-mode", "{{approval}}"]
new_session = ["--session-id", "{{session}}"]
resume = ["--resume", "{{session}}"]
worktree = ["--worktree", "{{worktree}}"]
approvals = ["plan", "auto-edit", "yolo"]

[harnesses.chatonly]
command = ["{agent}"]
"""
    )
    # The tmux environment the sessions are made in. A test may point $TMUX or
    # $TMUX_TMPDIR elsewhere, and its monkeypatch is undone only after this cleanup.
    env = dict(os.environ)
    yield port
    listed = subprocess.run(
        ["tmux", "list-sessions", "-F", "#{session_name}"], capture_output=True, text=True, env=env
    )
    for name in listed.stdout.split():
        if name.startswith(session):  # the server's session and any harness sessions
            subprocess.run(["tmux", "kill-session", "-t", f"={name}"], capture_output=True, env=env)
