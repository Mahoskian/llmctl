"""Tool-call check, benchmarks, harness wiring, resources and model management."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import tomlkit
from typer.testing import CliRunner

from llmctl.cli import app
from llmctl.commands import bench, harness, model, start, status
from llmctl.core import config, gpu, toolcheck
from llmctl.core import config as core_config
from llmctl.core import library as core_library
from llmctl.core.controller import Controller
from llmctl.core.models import BenchResult, HarnessEnv, LlmctlError

needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
runner = CliRunner()


# ------------------------------------------------------------ tool check


def _call(name: str, arguments: object) -> dict:
    return {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def test_judge_accepts_a_well_formed_call():
    verdict = toolcheck.judge(_call("read_file", '{"path": "/etc/hostname"}'))
    assert verdict.ok
    assert verdict.arguments == {"path": "/etc/hostname"}


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ({"content": "It contains your hostname."}, "answered in text"),
        (_call("read_file", '{"path": '), "not valid JSON"),
        (_call("open_file", '{"path": "/x"}'), "does not exist"),
        (_call("read_file", '{"file": "/x"}'), "missing the required"),
        (_call("read_file", "[]"), "missing the required"),
    ],
)
def test_judge_rejects_bad_calls(message, reason):
    verdict = toolcheck.judge(message)
    assert not verdict.ok
    assert reason in verdict.detail


@needs_tmux
def test_check_against_a_server(fake):
    with pytest.raises(LlmctlError, match="no server is answering"):
        bench.tools()
    start.run("good", timeout=20)
    assert bench.tools().ok


@needs_tmux
def test_check_fails_for_a_model_that_cannot_call_tools(fake):
    start.run("mute", timeout=20)
    result = bench.tools()
    assert not result.ok
    assert result.content == "I cannot do that."
    out = runner.invoke(app, ["bench", "tools", "--json"])
    assert out.exit_code == 1
    assert json.loads(out.stdout)["ok"] is False


# ----------------------------------------------------------------- bench


@needs_tmux
def test_bench_starts_measures_stops_and_saves(fake):
    result = bench.run("good", ctx=2048)
    assert isinstance(result, BenchResult)
    assert (result.gen_tokens_per_s, result.prompt_tokens_per_s) == (20.0, 300)
    assert (result.gpu_layers, result.total_layers) == (10, 20)
    assert (result.ctx, result.tool_call_ok) == (2048, True)
    assert result.load_seconds is not None
    assert status.run().state == "stopped"  # it cleaned up after itself

    saved = bench.history()
    assert [r.model for r in saved.results] == ["good"]
    assert saved.results[0] == result
    assert bench.history("other").results == []


@needs_tmux
def test_bench_starts_its_server_with_one_slot_whatever_the_setting(fake, monkeypatch):
    path = config.config_path()
    path.write_text(path.read_text().replace("ctx = 4096", "ctx = 4096\nparallel = 2"))
    plans = []
    real_start = Controller.start

    def spy(self, plan, **kwargs):
        plans.append(plan)
        return real_start(self, plan, **kwargs)

    monkeypatch.setattr(Controller, "start", spy)
    result = bench.run("good", tools=False)
    # One request is measured at a time, so it gets the whole context, as before slots.
    assert [(plan.parallel, plan.slot_ctx) for plan in plans] == [(1, 4096)]
    assert plans[0].command[plans[0].command.index("--parallel") + 1] == "1"
    assert result.ctx == 4096


@needs_tmux
def test_bench_measures_a_running_server_in_place(fake):
    start.run("good", ctx=1024, timeout=20)
    result = bench.run("good", ctx=9999)  # ctx is ignored: it measures what is running
    assert result.ctx == 1024
    assert result.load_seconds is None
    assert status.run().state == "running"  # left alone


@needs_tmux
def test_bench_never_interrupts_another_model(fake):
    start.run("good", timeout=20)
    with pytest.raises(LlmctlError, match="'good' is running"):
        bench.run("mute")
    assert status.run().model == "good"


@needs_tmux
def test_bench_reports_a_model_that_will_not_start(fake):
    with pytest.raises(LlmctlError, match="did not start"):
        bench.run("broken")
    assert bench.history().results == []


def test_benchmarks_cli_when_empty():
    out = runner.invoke(app, ["bench", "history"])
    assert out.exit_code == 0
    assert "No benchmarks saved yet" in out.stdout


# --------------------------------------------------------------- harness


@needs_tmux
def test_env_points_at_the_server(fake):
    with pytest.raises(LlmctlError, match="no server is running"):
        harness.env()
    start.run("good", timeout=20)
    env = harness.env()
    assert isinstance(env, HarnessEnv)
    assert env.variables["OPENAI_BASE_URL"] == f"http://127.0.0.1:{fake}/v1"
    assert env.variables["OPENAI_MODEL"] == "fake-model"
    assert env.variables["OPENAI_API_KEY"]

    out = runner.invoke(app, ["harness", "env"])
    assert f"export OPENAI_BASE_URL=http://127.0.0.1:{fake}/v1" in out.stdout.splitlines()


@needs_tmux
def test_run_execs_the_command_with_the_variables(fake, monkeypatch):
    start.run("good", timeout=20)
    seen = {}

    def fake_exec(program, argv):
        import os

        seen.update(program=program, argv=argv, url=os.environ["OPENAI_BASE_URL"])

    monkeypatch.setattr("os.execvp", fake_exec)
    harness.run(["env", "-0"], tmux=False)
    assert seen == {"program": "env", "argv": ["env", "-0"], "url": f"http://127.0.0.1:{fake}/v1"}


@needs_tmux
def test_run_rejects_missing_commands(fake):
    with pytest.raises(LlmctlError, match="nothing to run"):
        harness.run([])
    with pytest.raises(LlmctlError, match="no server is running"):
        harness.run(["qwen"])
    start.run("good", timeout=20)
    with pytest.raises(LlmctlError, match="command not found"):
        harness.run(["no-such-harness-xyz"])


# ------------------------------------------------------------- resources


@needs_tmux
def test_status_reports_memory_of_the_server(fake):
    start.run("good", timeout=20)
    resources = status.run().resources
    assert resources is not None
    assert resources.ram_mib and resources.ram_mib > 0


FAKE_NVIDIA_SMI = '''#!{python}
"""Pretends to be nvidia-smi: prints what the test recorded for each query."""
import sys

replies = {replies!r}
failing = {failing!r}
code = {code}
for arg in sys.argv[1:]:
    # surrogateescape lets a reply carry a byte that is not UTF-8, as a real name can.
    sys.stdout.buffer.write(replies.get(arg, "").encode("utf-8", "surrogateescape"))
    if arg in failing:
        code = 255
sys.exit(code)
'''

GPUS = "--query-gpu=name,memory.used,memory.total"
APPS = "--query-compute-apps=pid,name,used_memory"


def two_cards(server_pid: int) -> dict[str, str]:
    """What nvidia-smi prints on a two-card machine where the server spans both cards."""
    server = f"{server_pid}, /opt/llama.cpp/build/bin/llama-server"
    return {
        GPUS: "NVIDIA GeForce RTX 4090, 20512, 24564\nNVIDIA GeForce RTX 3090, 9310, 24576\n",
        APPS: f"{server}, 18944\n{server}, 8200\n777, /usr/lib/xorg/Xorg, 412\n",
    }


@pytest.fixture
def nvidia_smi(tmp_path, monkeypatch):
    """Puts a stand-in nvidia-smi first on PATH; call it with the replies to give."""
    folder = tmp_path / "nvidia-bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")

    def install(replies: dict[str, str], code: int = 0, failing: tuple[str, ...] = ()) -> None:
        """`code` is the exit status of every call; a query in `failing` exits 255."""
        script = folder / "nvidia-smi"
        script.write_text(
            FAKE_NVIDIA_SMI.format(
                python=sys.executable, replies=replies, failing=failing, code=code
            )
        )
        script.chmod(0o755)

    return install


def test_gpu_info_reads_every_card(nvidia_smi):
    nvidia_smi(two_cards(4242))
    card = gpu.info()
    assert [(c.index, c.name, c.used_mib, c.total_mib) for c in card.cards] == [
        (0, "NVIDIA GeForce RTX 4090", 20512, 24564),
        (1, "NVIDIA GeForce RTX 3090", 9310, 24576),
    ]
    assert (card.used_mib, card.total_mib) == (20512 + 9310, 24564 + 24576)
    # The server has a row on each card: one entry, with the memory of both.
    assert [(p.pid, p.name, p.vram_mib) for p in card.processes] == [
        (4242, "llama-server", 18944 + 8200),
        (777, "Xorg", 412),
    ]


@pytest.mark.parametrize(
    "second", ["[N/A], [N/A]", "[N/A], 24576", "9310, [N/A]"], ids=["both", "used", "total"]
)
def test_gpu_info_leaves_out_a_total_it_cannot_read_whole(nvidia_smi, second):
    replies = two_cards(4242)
    replies[GPUS] = f"NVIDIA GeForce RTX 4090, 20512, 24564\nNVIDIA GeForce RTX 3090, {second}\n"
    nvidia_smi(replies)
    assert gpu.info() is None


NVML_ERROR = "Failed to initialize NVML: Unknown Error\n"


@pytest.mark.parametrize("failure", ["exit", "timeout"])
def test_gpu_info_leaves_out_what_it_read_when_the_process_query_fails(
    nvidia_smi, monkeypatch, failure
):
    # Cards read and no process known would say that nothing else holds VRAM.
    replies = two_cards(4242)
    if failure == "exit":
        replies[APPS] = NVML_ERROR
        nvidia_smi(replies, failing=(APPS,))
    else:
        nvidia_smi(replies)
        run = subprocess.run

        def slow_apps(args, *rest, **kwargs):
            if APPS in args:
                raise subprocess.TimeoutExpired(args, 5)
            return run(args, *rest, **kwargs)

        monkeypatch.setattr(gpu.subprocess, "run", slow_apps)
    assert gpu.info() is None


def test_gpu_info_reads_a_process_name_that_is_not_utf8(nvidia_smi):
    replies = two_cards(4242)
    replies[APPS] = "4242, /opt/\udcffweird, 100\n"  # the byte 0xff
    nvidia_smi(replies)
    assert [(p.pid, p.name) for p in gpu.info().processes] == [(4242, "\ufffdweird")]


def test_gpu_info_reads_cards_that_no_process_uses(nvidia_smi):
    # An idle GPU: the process query succeeds with nothing to list, unlike when it fails.
    replies = two_cards(4242)
    replies[APPS] = ""
    nvidia_smi(replies)
    card = gpu.info()
    assert [c.name for c in card.cards] == ["NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 3090"]
    assert card.processes == []


@needs_tmux
def test_status_totals_the_memory_of_every_card(fake, nvidia_smi):
    start.run("good", timeout=20)
    pid = Controller(config.load()).session.pid()
    nvidia_smi(two_cards(pid))
    resources = status.run().resources
    assert (resources.gpu_used_mib, resources.gpu_total_mib) == (20512 + 9310, 24564 + 24576)
    assert resources.vram_mib == 18944 + 8200
    assert [(p.name, p.vram_mib) for p in resources.others] == [("Xorg", 412)]


@needs_tmux
def test_status_json_of_one_card_keeps_its_fields(fake, nvidia_smi):
    start.run("good", timeout=20)
    pid = Controller(config.load()).session.pid()
    nvidia_smi(
        {
            GPUS: "NVIDIA GeForce RTX 5070 Ti, 4300, 16303\n",
            APPS: f"{pid}, /opt/llama.cpp/build/bin/llama-server, 3900\n",
        }
    )
    out = runner.invoke(app, ["status", "--json"])
    assert out.exit_code == 0
    resources = json.loads(out.stdout)["resources"]
    assert (resources["gpu_used_mib"], resources["gpu_total_mib"]) == (4300, 16303)
    assert (resources["vram_mib"], resources["others"]) == (3900, [])
    assert resources["gpus"] == [
        {"index": 0, "name": "NVIDIA GeForce RTX 5070 Ti", "used_mib": 4300, "total_mib": 16303}
    ]
    # The plain view of one card is as it was: no line per card.
    plain = runner.invoke(app, ["status"]).stdout
    assert "vram:    3.8 GB of 15.9 GB\n" in plain
    assert "gpu 0:" not in plain


@needs_tmux
def test_status_shows_each_card_when_there_are_several(fake, nvidia_smi):
    start.run("good", timeout=20)
    nvidia_smi(two_cards(Controller(config.load()).session.pid()))
    out = runner.invoke(app, ["status", "--json"])
    assert out.exit_code == 0
    cards = json.loads(out.stdout)["resources"]["gpus"]
    assert [(c["index"], c["name"], c["used_mib"], c["total_mib"]) for c in cards] == [
        (0, "NVIDIA GeForce RTX 4090", 20512, 24564),
        (1, "NVIDIA GeForce RTX 3090", 9310, 24576),
    ]
    plain = runner.invoke(app, ["status"]).stdout
    assert "vram:    26.5 GB of 48.0 GB\n" in plain
    assert "gpu 0:   NVIDIA GeForce RTX 4090, 20.0 GB of 24.0 GB in use\n" in plain
    assert "gpu 1:   NVIDIA GeForce RTX 3090, 9.1 GB of 24.0 GB in use\n" in plain


def test_gpu_info_survives_a_missing_nvidia_smi(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert gpu.info() is None
    assert gpu.total_rss_mib([2**30]) is None


@pytest.mark.parametrize(
    "error", [OSError("Permission denied"), subprocess.TimeoutExpired("nvidia-smi", 5)]
)
def test_gpu_info_survives_nvidia_smi_that_cannot_run(monkeypatch, error):
    def run(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(gpu.subprocess, "run", run)
    assert gpu.info() is None


NO_DRIVER = (
    "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. "
    "Make sure that the latest NVIDIA driver is installed and running.\n"
)


@needs_tmux
@pytest.mark.parametrize(
    "nvidia",
    [
        "missing",
        {"replies": {GPUS: NO_DRIVER, APPS: NO_DRIVER}, "code": 9},
        {"replies": {GPUS: "No devices were found\n", APPS: ""}, "code": 6},
        {"replies": {GPUS: "No devices were found\n", APPS: ""}, "code": 0},
        {"replies": {**two_cards(1), APPS: NVML_ERROR}, "failing": (APPS,)},
    ],
    ids=["missing", "no-driver", "no-devices", "unparsable", "process-query-fails"],
)
def test_commands_work_without_gpu_figures(fake, nvidia_smi, monkeypatch, nvidia):
    if nvidia == "missing":
        which = shutil.which
        monkeypatch.setattr(
            gpu.shutil,
            "which",
            lambda name, *a, **k: None if name == "nvidia-smi" else which(name, *a, **k),
        )
    else:
        nvidia_smi(**nvidia)
    started = runner.invoke(app, ["start", "good", "--json"])
    assert started.exit_code == 0
    assert json.loads(started.stdout)["warnings"] == []
    out = runner.invoke(app, ["status", "--json"])
    assert out.exit_code == 0
    resources = json.loads(out.stdout)["resources"]
    assert resources["ram_mib"] > 0
    memory = ("vram_mib", "gpu_used_mib", "gpu_total_mib", "gpus", "others")
    assert [resources[key] for key in memory] == [None, None, None, [], []]
    assert runner.invoke(app, ["status"]).exit_code == 0
    benched = runner.invoke(app, ["bench", "run", "good", "--json"])
    assert benched.exit_code == 0
    result = json.loads(benched.stdout)
    assert (result["vram_mib"], result["other_vram_mib"]) == (None, None)
    assert runner.invoke(app, ["bench", "history"]).exit_code == 0


def test_gpu_info_parses_nvidia_smi(monkeypatch):
    replies = {
        "--query-gpu=name,memory.used,memory.total": [["RTX 5070 Ti", "4300", "16303"]],
        "--query-compute-apps=pid,name,used_memory": [
            ["111", "/games/Terraria.bin.x86_64", "2333"],
            ["222", "/x/llama-server", "[N/A]"],
        ],
    }
    monkeypatch.setattr(gpu, "_query", lambda *args: replies[args[0]])
    card = gpu.info()
    assert (card.used_mib, card.total_mib) == (4300, 16303)
    assert [(p.name, p.vram_mib) for p in card.processes] == [
        ("Terraria.bin.x86_64", 2333),
        ("llama-server", 0),
    ]


@needs_tmux
def test_start_warns_when_something_else_holds_vram(fake, monkeypatch):
    from llmctl.core.models import GpuCard, GpuInfo, GpuProcess

    card = GpuInfo(
        cards=[GpuCard(index=0, name="gpu", used_mib=3000, total_mib=16000)],
        processes=[GpuProcess(pid=1, name="Terraria.bin.x86_64", vram_mib=2333)],
    )
    monkeypatch.setattr(gpu, "info", lambda: card)
    result = start.run("good", timeout=20)
    assert len(result.warnings) == 1
    assert "Terraria.bin.x86_64 is holding 2.3 GB" in result.warnings[0]


# ------------------------------------------------------ model management


@pytest.fixture
def gguf_dir(tmp_path):
    folder = tmp_path / "models" / "Org" / "Cool-Model-GGUF"
    folder.mkdir(parents=True)
    (folder / "Cool-Model-Q4_K_M.gguf").write_text("x" * 10)
    (folder / "mmproj-Cool-Model-F16.gguf").write_text("x")
    return tmp_path / "models"


def test_add_registers_a_model_and_finds_its_vision_file(gguf_dir):
    file = gguf_dir / "Org" / "Cool-Model-GGUF" / "Cool-Model-Q4_K_M.gguf"
    before = [m.name for m in model.list_().models]
    result = model.add(file, ctx=32768, args=["--temp", "0.7"])
    assert result.name == "cool-model-q4-k-m"
    assert result.mmproj.name == "mmproj-Cool-Model-F16.gguf"

    after = model.list_().models
    assert [m.name for m in after] == [*before, "cool-model-q4-k-m"]  # existing ones untouched
    plan = start.plan("cool-model-q4-k-m")
    assert plan.ctx == 32768
    assert "--temp" in plan.command


def test_add_refuses_duplicates_and_non_models(gguf_dir):
    folder = gguf_dir / "Org" / "Cool-Model-GGUF"
    model.add(folder / "Cool-Model-Q4_K_M.gguf", name="cool")
    with pytest.raises(LlmctlError, match="already configured as 'cool'"):
        model.add(folder / "Cool-Model-Q4_K_M.gguf", name="other")
    with pytest.raises(LlmctlError, match="vision component"):
        model.add(folder / "mmproj-Cool-Model-F16.gguf")
    with pytest.raises(LlmctlError, match="not found"):
        model.add(folder / "missing.gguf")
    with pytest.raises(LlmctlError, match="invalid model name"):
        model.add(folder / "Cool-Model-Q4_K_M.gguf", name="has space")


def test_add_refuses_a_taken_name(gguf_dir):
    with pytest.raises(LlmctlError, match="named 'qwen' is already configured"):
        model.add(gguf_dir / "Org" / "Cool-Model-GGUF" / "Cool-Model-Q4_K_M.gguf", name="qwen")


def test_scan_lists_then_adds_new_models(gguf_dir):
    found = model.scan(gguf_dir)
    assert [(e.name, e.configured, e.added) for e in found.entries] == [
        ("cool-model-q4-k-m", False, False)
    ]  # the mmproj file is not listed as a model

    added = model.scan(gguf_dir, add_new=True)
    assert added.entries[0].added
    again = model.scan(gguf_dir, add_new=True)
    assert (again.entries[0].configured, again.entries[0].added) == (True, False)


def test_scan_cli_json(gguf_dir):
    out = runner.invoke(app, ["model", "scan", str(gguf_dir), "--json"])
    assert out.exit_code == 0
    assert json.loads(out.stdout)["entries"][0]["name"] == "cool-model-q4-k-m"
    assert core_library.slug(gguf_dir / "Qwen3.8-27B-Q6_K.gguf") == "qwen3-8-27b-q6-k"


def test_remove_forgets_a_model_but_keeps_the_rest_of_the_config(gguf_dir):
    file = gguf_dir / "Org" / "Cool-Model-GGUF" / "Cool-Model-Q4_K_M.gguf"
    model.add(file, name="cool")
    result = model.remove("qwen")
    assert result.name == "qwen" and result.deleted == []
    assert [m.name for m in model.list_().models] == ["inkling", "qwen-q4", "cool"]
    # Neighbours keep their settings and comments.
    text = result.config_path.read_text()
    assert "--no-op-offload: without it" in text
    assert start.plan("qwen-q4").ctx == 65536
    assert "\n\n\n" not in text

    model.remove("cool")  # a quoted-name block, last in the file
    assert [m.name for m in model.list_().models] == ["inkling", "qwen-q4"]
    assert file.exists()  # never deleted without the flag
    with pytest.raises(LlmctlError, match="unknown model"):
        model.remove("cool")


def test_remove_can_delete_files_but_spares_a_shared_vision_file(gguf_dir):
    folder = gguf_dir / "Org" / "Cool-Model-GGUF"
    (folder / "Cool-Model-Q8_0.gguf").write_text("y" * 20)
    model.add(folder / "Cool-Model-Q4_K_M.gguf", name="q4")
    model.add(folder / "Cool-Model-Q8_0.gguf", name="q8")
    vision = folder / "mmproj-Cool-Model-F16.gguf"

    first = model.remove("q4", delete_files=True)
    assert [p.name for p in first.deleted] == ["Cool-Model-Q4_K_M.gguf"]
    assert first.freed_bytes == 10
    assert vision.exists()  # q8 still uses it

    second = model.remove("q8", delete_files=True)
    assert {p.name for p in second.deleted} == {"Cool-Model-Q8_0.gguf", vision.name}
    assert not vision.exists()


def test_prune_drops_only_models_whose_file_is_gone(gguf_dir, tmp_path):
    file = gguf_dir / "Org" / "Cool-Model-GGUF" / "Cool-Model-Q4_K_M.gguf"
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        f"""server = "/bin/true"

[models.gone-a]
file = "{tmp_path}/deleted-a.gguf"

[models.cool]
file = "{file}"

[models.gone-b]
file = "{tmp_path}/deleted-b.gguf"
"""
    )
    assert model.prune().removed == ["gone-a", "gone-b"]
    assert [m.name for m in model.list_().models] == ["cool"]
    assert model.prune().removed == []


@needs_tmux
def test_remove_refuses_a_running_model(fake):
    start.run("good", timeout=20)
    with pytest.raises(LlmctlError, match="'good' is running"):
        model.remove("good", delete_files=True)
    assert status.run().state == "running"
    model.remove("mute")  # another model is fine


def test_scan_shows_the_configured_name(gguf_dir):
    model.add(gguf_dir / "Org" / "Cool-Model-GGUF" / "Cool-Model-Q4_K_M.gguf", name="cool")
    assert [(e.name, e.configured) for e in model.scan(gguf_dir).entries] == [("cool", True)]


# ------------------------------------------------------- named harnesses


def test_harness_list_has_the_builtins():
    listed = {h.name: h for h in harness.list_().harnesses}
    assert {"qwen", "aider"} <= set(listed)
    assert listed["qwen"].command[0] == "qwen"


def _settings() -> HarnessEnv:
    return HarnessEnv(
        url="http://127.0.0.1:8080/v1",
        model="inkling",
        variables={"OPENAI_API_KEY": "llmctl"},
    )


def test_resolve_fills_in_a_named_harness_and_passes_extra_arguments():
    command = harness.resolve(["qwen", "-p", "hi"], _settings())
    assert command[0] == "qwen"
    assert command[command.index("--openai-base-url") + 1] == "http://127.0.0.1:8080/v1"
    assert command[command.index("--model") + 1] == "inkling"
    assert command[-2:] == ["-p", "hi"]
    assert "openai/inkling" in harness.resolve(["aider"], _settings())


def test_resolve_leaves_other_commands_alone():
    assert harness.resolve(["python", "agent.py"], _settings()) == ["python", "agent.py"]


def test_config_can_add_and_override_harnesses(tmp_path):
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        """server = "/bin/true"

[harnesses.mine]
command = ["my-agent", "--endpoint", "{url}", "--as", "{model}"]

[harnesses.qwen]
command = ["qwen", "--yolo"]

[harnesses.broken]
command = ["x", "{nope}"]
"""
    )
    assert harness.resolve(["mine"], _settings()) == [
        "my-agent", "--endpoint", "http://127.0.0.1:8080/v1", "--as", "inkling",
    ]  # fmt: skip
    assert harness.resolve(["qwen"], _settings()) == ["qwen", "--yolo"]
    assert "aider" in {h.name for h in harness.list_().harnesses}  # built-ins remain
    with pytest.raises(LlmctlError, match="bad placeholder"):
        harness.resolve(["broken"], _settings())


@needs_tmux
def test_run_by_name_through_the_cli_passes_flags_to_the_harness(fake, monkeypatch, tmp_path):
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    cfg.write_text(cfg.read_text() + '\n[harnesses.echo]\ncommand = ["env", "X={model}"]\n')
    start.run("good", timeout=20)
    seen = {}
    monkeypatch.setattr("os.execvp", lambda program, argv: seen.update(argv=argv))
    out = runner.invoke(app, ["harness", "run", "--no-tmux", "echo", "--flag", "-p", "hi"])
    assert out.exit_code == 0, out.output
    assert seen["argv"] == ["env", "X=fake-model", "--flag", "-p", "hi"]


# ------------------------------------------------- harnesses in tmux


def _tmux(*args: str) -> str:
    import subprocess

    return subprocess.run(["tmux", *args], capture_output=True, text=True).stdout.strip()


@needs_tmux
def test_run_opens_a_harness_in_its_own_tmux_session(fake, tmp_path, monkeypatch):
    start.run("good", timeout=20)
    workdir = tmp_path / "project"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    probe = tmp_path / "seen.txt"
    command = ["sh", "-c", f'echo "$OPENAI_BASE_URL $PWD" > {probe}; sleep 60']

    opened = harness.run(command, attach=False)
    assert opened.created and opened.name == "sh"
    assert opened.session.endswith("-sh")
    for _ in range(50):
        if probe.exists() and probe.read_text().strip():
            break
        __import__("time").sleep(0.1)
    # The harness sees the server's address and starts in the caller's directory.
    assert probe.read_text().split() == [f"http://127.0.0.1:{fake}/v1", str(workdir)]
    assert _tmux("display-message", "-p", "-t", f"={opened.session}:", "#{history_limit}") == (
        "1000000"
    )
    assert _tmux("list-windows", "-t", f"={opened.session}", "-F", "#{window_name}") == "server"

    again = harness.run(command, attach=False)  # not started twice
    assert (again.created, again.session) == (False, opened.session)

    stopped = harness.stop("sh")
    assert stopped.was_running
    assert harness.stop("sh").was_running is False
    assert status.run().state == "running"  # the model server is untouched


@needs_tmux
def test_run_attaches_by_default(fake, monkeypatch):
    start.run("good", timeout=20)
    seen = {}
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.setattr("os.execvp", lambda program, argv: seen.update(argv=argv))
    opened = harness.run(["sleep", "60"])
    assert seen["argv"] == ["tmux", "attach-session", "-t", f"={opened.session}"]
    monkeypatch.setenv("TMUX", "/tmp/x,1,0")  # already inside tmux: switch, do not nest
    harness.run(["sleep", "60"])
    assert seen["argv"][1] == "switch-client"


@needs_tmux
def test_list_shows_which_harnesses_are_open(fake, tmp_path):
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    cfg.write_text(cfg.read_text() + '\n[harnesses.nap]\ncommand = ["sleep", "60"]\n')
    start.run("good", timeout=20)
    harness.run(["nap"], attach=False)
    listed = {h.name: h for h in harness.list_().harnesses}
    assert listed["nap"].session is not None and not listed["nap"].builtin
    assert listed["qwen"].session is None and listed["qwen"].builtin
    out = runner.invoke(app, ["harness", "stop", "nap", "--json"])
    assert json.loads(out.stdout)["was_running"] is True


def test_harness_add_remove_prune():
    added = harness.add("mine", ["sh", "-c", "echo {url} {model}"])
    assert added.names == ["mine"]
    assert harness.resolve(["mine", "x"], _settings()) == [
        "sh", "-c", "echo http://127.0.0.1:8080/v1 inkling", "x",
    ]  # fmt: skip
    with pytest.raises(LlmctlError, match="already in the config"):
        harness.add("mine", ["sh"])
    with pytest.raises(LlmctlError, match="bad placeholder"):
        harness.add("bad", ["x", "{nope}"])
    with pytest.raises(LlmctlError, match="invalid harness name"):
        harness.add("has space", ["x"])

    harness.add("ghost", ["no-such-program-xyz", "{url}"])
    assert harness.prune().names == ["ghost"]  # not installed; "mine" (sh) stays
    assert harness.prune().names == []

    with pytest.raises(LlmctlError, match="built in"):
        harness.remove("qwen")
    with pytest.raises(LlmctlError, match="unknown harness"):
        harness.remove("nope")
    assert harness.remove("mine").names == ["mine"]
    assert {h.name for h in harness.list_().harnesses} == {"qwen", "aider"}
    assert [m.name for m in model.list_().models] == ["inkling", "qwen", "qwen-q4"]  # untouched


def test_harness_add_cli_passes_flags_into_the_command():
    out = runner.invoke(
        app, ["harness", "add", "mine", "my-agent", "--url", "{url}", "-m", "{model}"]
    )
    assert out.exit_code == 0, out.output
    mine = next(h for h in harness.list_().harnesses if h.name == "mine")
    assert mine.command == ["my-agent", "--url", "{url}", "-m", "{model}"]


# ------------------------------------------------------ editing the config by hand

HAND_WRITTEN = """\
# My setup.
server = "/bin/true"  # a stand-in
port = 8080

[models.first]   # the everyday one
file = "{file}"
args = ["--temp", "1.0"]  # why: steadier answers

[models.big]
ctx = 131072  # long documents
file = "{file}"

# Agents I use.
[harnesses.mine]
command = ["sh", "-c", "echo {{url}}"]
"""


def test_config_edits_keep_comments_and_neighbouring_tables(gguf_dir, tmp_path):
    file = gguf_dir / "Org" / "Cool-Model-GGUF" / "Cool-Model-Q4_K_M.gguf"
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    original = HAND_WRITTEN.format(file=tmp_path / "other.gguf")
    cfg.write_text(original)

    model.add(file, name="cool")
    harness.add("theirs", ["sh"])
    text = cfg.read_text()
    assert text.startswith(original)  # everything before the additions is as it was
    assert [m.name for m in model.list_().models] == ["first", "big", "cool"]
    assert "theirs" in {h.name for h in harness.list_().harnesses}

    model.remove("cool")
    harness.remove("theirs")
    assert cfg.read_text() == original

    model.remove("first")  # a header with a comment after it
    head, _, tail = original.partition("[models.first]")
    assert cfg.read_text() == head + tail[tail.index("[models.big]") :]


def test_config_edits_work_on_inline_tables_and_dotted_keys(gguf_dir, tmp_path):
    file = gguf_dir / "Org" / "Cool-Model-GGUF" / "Cool-Model-Q4_K_M.gguf"
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    cfg.write_text(
        'server = "/bin/true"\n'
        f'models = {{ first = {{ file = "{tmp_path / "a.gguf"}" }} }}\n'
        "\n"
        "[harnesses]\n"
        'mine.command = ["sh"]  # dotted\n'
    )
    model.add(file, name="cool")
    harness.add("theirs", ["sh"])
    assert [m.name for m in model.list_().models] == ["first", "cool"]
    assert {"mine", "theirs"} <= {h.name for h in harness.list_().harnesses}
    lines = cfg.read_text().splitlines()
    first = f'first = {{ file = "{tmp_path / "a.gguf"}" }}'
    assert lines[1].startswith(f"models = {{ {first}, cool = {{")
    assert lines[3:5] == ["[harnesses]", 'mine.command = ["sh"]  # dotted']

    model.remove("first")
    harness.remove("mine")
    assert [m.name for m in model.list_().models] == ["cool"]
    assert "mine" not in {h.name for h in harness.list_().harnesses}
    assert "theirs" in {h.name for h in harness.list_().harnesses}


def test_config_edits_work_on_split_tables_and_a_missing_final_newline(gguf_dir, tmp_path):
    file = gguf_dir / "Org" / "Cool-Model-GGUF" / "Cool-Model-Q4_K_M.gguf"
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    original = (
        'server = "/bin/true"\n'
        "\n"
        f'[models.first]\nfile = "{tmp_path / "a.gguf"}"\n'
        "\n"
        '[harnesses.mine]\ncommand = ["sh"]\n'
        "\n"
        f'[models.second]\nfile = "{tmp_path / "b.gguf"}"'  # no newline at the end
    )
    cfg.write_text(original)
    model.add(file, name="cool")
    assert cfg.read_text().startswith(original + "\n\n[models.cool]\n")
    assert [m.name for m in model.list_().models] == ["first", "second", "cool"]

    model.remove("second")
    model.remove("cool")
    assert cfg.read_text() == original.partition("\n\n[models.second]")[0] + "\n"


def test_a_config_edit_that_cannot_be_written_leaves_the_file_alone(tmp_path):
    try:
        folder = tmp_path / "models"
        folder.mkdir()
        file = Path(os.fsdecode(bytes(folder) + b"/bad\xffname.gguf"))
        file.write_text("x")
    except OSError:
        pytest.skip("this file system needs UTF-8 file names")
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    before = cfg.read_text()
    with pytest.raises(LlmctlError, match="UTF-8") as caught:
        model.add(file, name="bad")
    assert caught.value.code == "invalid_argument"
    assert cfg.read_text() == before


def test_a_comment_right_above_a_header_goes_with_its_own_table_only(tmp_path):
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    original = HAND_WRITTEN.format(file=tmp_path / "other.gguf")
    cfg.write_text(original)
    model.remove("big")  # the table above the comment that heads the harness
    head, _, tail = original.partition("[models.big]")
    assert cfg.read_text() == head + tail[tail.index("# Agents I use.") :]

    cfg.write_text(
        'server = "/bin/true"\n'
        "\n"
        "# The old agent.\n"
        "[harnesses.old]\n"
        'command = ["old"]\n'
        "# Mine, with no blank line above.\n"
        "[harnesses.mine]\n"
        'command = ["sh"]\n'
        "\n"
        "[models.a]\n"
        f'file = "{tmp_path / "a.gguf"}"\n'
        "\n"
        "# The end.\n"
    )
    harness.remove("old")
    model.remove("a")
    assert cfg.read_text() == (
        'server = "/bin/true"\n'
        "\n"
        "# Mine, with no blank line above.\n"
        "[harnesses.mine]\n"
        'command = ["sh"]\n'
        "\n"
        "# The end.\n"
    )


def test_a_comment_right_above_a_header_stays_when_the_tables_are_out_of_order(tmp_path):
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    cfg.write_text(
        'server = "/bin/true"\n'
        "\n"
        "# First models.\n"
        "[models.a]\n"
        f'file = "{tmp_path / "a.gguf"}"\n'
        "\n"
        "# Agents.\n"
        "[harnesses.mine]\n"
        'command = ["sh"]\n'
        "\n"
        "# More models.\n"
        "[models.b]\n"
        f'file = "{tmp_path / "b.gguf"}"\n'
    )
    model.remove("a")
    assert cfg.read_text() == (
        'server = "/bin/true"\n'
        "\n"
        "# Agents.\n"
        "[harnesses.mine]\n"
        'command = ["sh"]\n'
        "\n"
        "# More models.\n"
        "[models.b]\n"
        f'file = "{tmp_path / "b.gguf"}"\n'
    )


def test_a_table_added_after_blank_lines_gets_one_blank_line_before_it(gguf_dir, tmp_path):
    file = gguf_dir / "Org" / "Cool-Model-GGUF" / "Cool-Model-Q4_K_M.gguf"
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    original = cfg.read_text()
    cfg.write_text(original + "\n\n\n")
    model.add(file, name="cool")
    assert cfg.read_text().startswith(original + "\n[models.cool]\n")


def test_a_config_edit_that_would_not_load_leaves_the_file_alone(tmp_path):
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    before = cfg.read_text()
    with pytest.raises(LlmctlError, match="bad config file") as caught:
        core_config.edit(lambda document: document.update({"port": "not a number"}))
    assert caught.value.code == "bad_config"
    assert cfg.read_text() == before


def test_a_document_still_finds_its_tables_after_a_comment_moves_up():
    document = tomlkit.parse(
        'server = "x"\n\n[harnesses.old]\ncommand = ["old"]\n# Mine.\n[harnesses.mine]\n'
        'command = ["sh"]\n\n[models.a]\nfile = "a.gguf"\n'
    )
    core_config.remove_table(document, "harnesses", "old")
    assert document["harnesses"]["mine"]["command"] == ["sh"]
    assert document["models"]["a"]["file"] == "a.gguf"

    # A table split around others is indexed by a tuple of places.
    document = tomlkit.parse(
        'server = "x"\n[models.a]\nfile = "a"\n# Heading h.\n[harnesses.h]\ncommand = ["h"]\n'
        '[models.b]\nfile = "b"\n[harnesses.g]\ncommand = ["g"]\n'
    )
    core_config.remove_table(document, "models", "a")
    assert list(document["harnesses"]) == ["h", "g"]
    assert list(document["models"]) == ["b"]


def test_a_removed_table_with_a_sub_table_leaves_the_comment_above_the_next():
    document = tomlkit.parse(
        '[models.a]\nfile = "a"\n[models.a.meta]\nk = 1\n'
        '# c2\n# c3\n[harnesses.h]\ncommand = ["sh"]\n'
    )
    core_config.remove_table(document, "models", "a")
    assert tomlkit.dumps(document) == '# c2\n# c3\n[harnesses.h]\ncommand = ["sh"]\n'


def test_comments_that_run_on_from_the_last_table_go_with_it():
    document = tomlkit.parse('[models.z]\nfile = "z"\n\n[models.a]\nfile = "a"\n# mmproj = "x"\n')
    core_config.remove_table(document, "models", "a")
    assert tomlkit.dumps(document).rstrip("\n") == '[models.z]\nfile = "z"'


def test_a_models_header_split_around_another_table_keeps_its_comments(tmp_path):
    cfg = tmp_path / "config" / "llmctl" / "config.toml"
    rest = '[harnesses.mine]\ncommand = ["sh"]\n\n[models.b]\nfile = "b.gguf"\n'
    cfg.write_text(
        'server = "/bin/true"\n\n# Models.\n[models]\n[models.a]\nfile = "a.gguf"\n'
        f"# Agents I use.\n{rest}"
    )
    model.remove("a")
    kept = 'server = "/bin/true"\n\n# Models.\n[models]\n# Agents I use.\n'
    assert cfg.read_text() == kept + rest

    for entry in ('a.file = "a.gguf"', 'a = { file = "a.gguf" }'):
        document = tomlkit.parse(f"[models]\n{entry}\n# Agents I use.\n{rest}")
        core_config.remove_table(document, "models", "a")
        assert tomlkit.dumps(document) == f"[models]\n# Agents I use.\n{rest}"
        assert list(document["models"]) == ["b"]

    # The removed model's sub-table sits in a later part of the split [models].
    for entry in ('[models.a]\nfile = "a.gguf"', 'a.file = "a.gguf"'):
        document = tomlkit.parse(
            f"[models]\n{entry}\n# Agents I use.\n{rest}\n[models.a.notes]\nsource = 1\n"
        )
        core_config.remove_table(document, "models", "a")
        assert tomlkit.dumps(document) == f"[models]\n# Agents I use.\n{rest}\n"
        assert list(document["models"]) == ["b"]
