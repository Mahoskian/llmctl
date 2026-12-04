"""Router mode: one llama-server that serves every configured model, from a presets file
llmctl writes. Planning needs no server; the lifecycle runs the stand-in as a router."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llmctl.cli import app, main
from llmctl.commands import bench, harness, model, restart, start, status, stop
from llmctl.core import config, gpu, harnesses, jobs, server
from llmctl.core.controller import Controller, Record
from llmctl.core.errors import ErrorCode
from llmctl.core.models import (
    GpuCard,
    GpuInfo,
    GpuProcess,
    LlmctlError,
    RouterModel,
    RouterPlan,
    ServePlan,
    ServerStatus,
    StartResult,
)
from llmctl.core.tmux import TmuxSession
from llmctl.ui import views

runner = CliRunner()
needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")

HOME = Path.home()


def _router_mode() -> None:
    path = config.config_path()
    path.write_text('mode = "router"\n' + path.read_text())


def _add_model(text: str) -> None:
    path = config.config_path()
    path.write_text(path.read_text() + text)


def _main(argv, monkeypatch, capsys) -> tuple[int, str, str]:
    """Run `llmctl argv` as the installed command does: exit code, stdout, stderr."""
    monkeypatch.setattr("sys.argv", ["llmctl", *argv])
    with pytest.raises(SystemExit) as exit_info:
        main()
    out = capsys.readouterr()
    return exit_info.value.code, out.out, out.err


# ------------------------------------------------------------------ the plan


def test_single_is_the_default_mode():
    assert config.load().mode == "single"
    assert config.mode() == "single"


def test_mode_is_read_without_writing_a_config():
    config.config_path().unlink()
    assert config.mode() == "single"
    assert not config.config_path().exists()


def test_an_unknown_mode_is_a_bad_config():
    path = config.config_path()
    path.write_text('mode = "both"\n' + path.read_text())
    with pytest.raises(LlmctlError, match="bad config file") as error:
        config.load()
    assert error.value.code is ErrorCode.BAD_CONFIG


def test_the_router_plan_has_a_preset_per_model():
    _router_mode()
    plan = start.plan()
    assert isinstance(plan, RouterPlan)
    presets_file = config.state_dir() / "presets.ini"
    assert plan.presets_file == presets_file
    assert plan.command == [
        str(HOME / "llama.cpp/build/bin/llama-server"),
        "--models-preset", str(presets_file),
        "--host", "127.0.0.1",
        "--port", "8080",
    ]  # fmt: skip
    assert plan.url == "http://127.0.0.1:8080"
    assert [(m.name, m.ctx, m.parallel, m.slot_ctx, m.vision) for m in plan.models] == [
        ("inkling", 131072, 1, 131072, False),
        ("qwen", 65536, 1, 65536, False),
        ("qwen-q4", 65536, 1, 65536, False),
    ]
    models = HOME / "models"
    assert plan.presets == (
        "; Written by llmctl from its config at each start of the router: edits here are lost.\n"
        "version = 1\n"
        "\n"
        "[inkling]\n"
        f"model = {models}/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q6_K.gguf\n"
        "no-mmproj = true\n"
        "no-op-offload = true\n"
        "temp = 1.0\n"
        "c = 131072\n"
        "fitt = 1024\n"
        "jinja = true\n"
        "parallel = 1\n"
        "\n"
        "[qwen]\n"
        f"model = {models}/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q6_K.gguf\n"
        "no-mmproj = true\n"
        "ctk = q8_0\n"
        "ctv = q8_0\n"
        "c = 65536\n"
        "fitt = 1024\n"
        "jinja = true\n"
        "parallel = 1\n"
        "\n"
        "[qwen-q4]\n"
        f"model = {models}/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf\n"
        "no-mmproj = true\n"
        "ctk = q8_0\n"
        "ctv = q8_0\n"
        "c = 65536\n"
        "fitt = 1024\n"
        "jinja = true\n"
        "parallel = 1\n"
    )


def test_a_preset_holds_what_the_command_of_a_single_server_does():
    _router_mode()
    router = start.plan()
    for routed in router.models:
        single = start.plan(routed.name)
        flags = single.command[1:]
        section = router.presets.split(f"[{routed.name}]\n")[1].split("\n\n")[0]
        options = dict(line.split(" = ", 1) for line in section.splitlines())
        assert options["model"] == flags[flags.index("-m") + 1] == str(single.file)
        assert options["c"] == flags[flags.index("-c") + 1]
        assert options["fitt"] == flags[flags.index("-fitt") + 1]
        assert options["parallel"] == flags[flags.index("--parallel") + 1]
        assert options["no-mmproj"] == "true" and "--no-mmproj" in flags
        assert options["jinja"] == "true" and "--jinja" in flags
        # The router names each model by its section, as --alias names a single server's.
        assert flags[flags.index("--alias") + 1] == routed.name


def test_overrides_win_for_every_model():
    _router_mode()
    plan = start.plan(ctx=8192, parallel=2, headroom=0, port=9000, host="0.0.0.0", vision=True)
    assert plan.command[-4:] == ["--host", "0.0.0.0", "--port", "9000"]
    assert (plan.headroom, plan.vision) == (0, True)
    assert {(m.ctx, m.parallel, m.slot_ctx, m.vision) for m in plan.models} == {
        (8192, 2, 4096, True)
    }
    assert plan.presets.count("c = 8192\n") == 3
    assert plan.presets.count("parallel = 2\n") == 3
    assert plan.presets.count("fitt = 0\n") == 3
    assert "no-mmproj" not in plan.presets
    assert f"mmproj = {HOME}/models/Qwen3.8-27B-GGUF/mmproj-Qwen3.8-27B-BF16.gguf\n" in (
        plan.presets
    )


def test_vision_loads_only_the_component_a_model_has():
    _router_mode()
    _add_model('\n[models.textonly]\nfile = "/m/text.gguf"\n')
    plan = start.plan(vision=True)
    assert [m.vision for m in plan.models] == [True, True, True, False]
    section = plan.presets.split("[textonly]\n")[1]
    assert "no-mmproj = true\n" in section


def test_slots_come_from_each_model():
    _router_mode()
    _add_model('\n[models.multi]\nfile = "/m/multi.gguf"\nctx = 8000\nparallel = 4\n')
    plan = start.plan()
    multi = plan.models[-1]
    assert (multi.name, multi.parallel, multi.slot_ctx) == ("multi", 4, 2000)
    assert plan.presets.endswith("c = 8000\nfitt = 1024\njinja = true\nparallel = 4\n")


def test_args_become_keys_with_one_value_each():
    options = server._args_options(
        "m",
        ["--no-op-offload", "-ngl", "-1", "--temp", "0.7", "-ot", "blk=CPU", "-cb"],
    )
    assert options == {
        "no-op-offload": "true",
        "ngl": "-1",
        "temp": "0.7",
        "ot": "blk=CPU",
        "cb": "true",
    }


def test_the_options_llmctl_sets_win_over_the_args():
    _router_mode()
    _add_model(
        '\n[models.own]\nfile = "/m/own.gguf"\nctx = 4096\n'
        'args = ["-c", "1", "--ctx-size", "2", "-np", "3", "--no-jinja", "-m", "/x", '
        '"--fit-target", "9", "--mmproj-auto", "--top-k", "20"]\n'
    )
    section = start.plan().presets.split("[own]\n")[1]
    assert section == (
        "model = /m/own.gguf\n"
        "no-mmproj = true\n"
        "top-k = 20\n"
        "c = 4096\n"
        "fitt = 1024\n"
        "jinja = true\n"
        "parallel = 1\n"
    )


def test_a_value_may_be_a_negative_number_of_any_spelling():
    assert server._args_options("m", ["--temp", "-.5", "-ngl", "-1"]) == {
        "temp": "-.5",
        "ngl": "-1",
    }


def test_a_long_flag_is_written_as_llama_server_reads_it():
    # Its command line reads "_" in a "--" flag as "-"; its presets file knows only "-".
    options = server._args_options("m", ["--n_gpu_layers", "99", "--no_op_offload", "-ot", "a_b"])
    assert options == {"n-gpu-layers": "99", "no-op-offload": "true", "ot": "a_b"}
    with pytest.raises(LlmctlError, match="gives --ctx-size more than once"):
        server._args_options("m", ["--ctx_size", "1", "--ctx-size", "2"])


@pytest.mark.parametrize(
    "flag",
    [
        *("-m", "--model", "-mm", "--mmproj", "--mmproj-auto", "--no-mmproj"),
        *("--no-mmproj-auto", "-c", "--ctx-size", "-fitt", "--fit-target", "--jinja"),
        *("--no-jinja", "-np", "--parallel", "--ctx_size", "--fit_target", "--no_mmproj_auto"),
    ],
)
def test_every_spelling_of_an_option_llmctl_sets_is_left_out_of_the_args(flag):
    _router_mode()
    _add_model(f'\n[models.own]\nfile = "/m/own.gguf"\nargs = ["{flag}", "1"]\n')
    section = start.plan().presets.split("[own]\n")[1]
    assert section == (
        "model = /m/own.gguf\n"
        "no-mmproj = true\n"
        "c = 65536\n"
        "fitt = 1024\n"
        "jinja = true\n"
        "parallel = 1\n"
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--temp", "1.0", "0.5"], "cannot write '0.5' of its args"),
        (["temp"], "cannot write 'temp' of its args"),
        (["--temp=1.0"], "cannot write '--temp=1.0' of its args"),
        (["-1"], "cannot write '-1' of its args"),
        (["-ot", "a=CPU", "-ot", "b=CPU"], "gives -ot more than once"),
        (["--chat-template", "x #y"], "cannot write chat-template = 'x #y'"),
        (["--chat-template", "x;y"], "cannot write chat-template = 'x;y'"),
        (["--chat-template", " x"], "cannot write chat-template = ' x'"),
    ],
)
def test_args_a_presets_file_cannot_hold_are_refused(args, message):
    _router_mode()
    _add_model(f'\n[models.odd]\nfile = "/m/odd.gguf"\nargs = {json.dumps(args)}\n')
    with pytest.raises(LlmctlError, match=message) as error:
        start.plan()
    assert error.value.code is ErrorCode.BAD_CONFIG
    assert "odd" in error.value.message


def test_a_path_a_presets_file_cannot_hold_is_refused():
    _router_mode()
    _add_model('\n[models.hash]\nfile = "/m/#1.gguf"\n')
    with pytest.raises(LlmctlError, match="cannot write model = '/m/#1.gguf'") as error:
        start.plan()
    assert error.value.hint is not None and "'#'" in error.value.hint


def test_a_name_a_presets_file_cannot_hold_is_refused():
    _router_mode()
    _add_model('\n[models."a:b"]\nfile = "/m/ab.gguf"\n')
    with pytest.raises(LlmctlError, match="model 'a:b' cannot be named") as error:
        start.plan()
    assert error.value.code is ErrorCode.BAD_CONFIG


def test_slots_a_model_cannot_serve_are_refused_by_its_name():
    _router_mode()
    _add_model('\n[models.tiny]\nfile = "/m/tiny.gguf"\nctx = 2\nparallel = 3\n')
    with pytest.raises(LlmctlError, match="model 'tiny': 3 slots cannot share 2 tokens"):
        start.plan()
    with pytest.raises(LlmctlError, match="model 'inkling': parallel must be 1 or more"):
        start.plan(parallel=0)


def test_a_router_needs_a_model():
    config.config_path().write_text('mode = "router"\nserver = "/bin/true"\n')
    with pytest.raises(LlmctlError, match="no models for the router") as error:
        start.plan()
    assert error.value.code is ErrorCode.MODEL_NOT_FOUND


def test_a_named_model_still_gets_a_server_of_its_own():
    _router_mode()
    assert isinstance(start.plan("qwen"), ServePlan)


def test_without_router_mode_a_model_must_be_named():
    with pytest.raises(LlmctlError, match="no model given") as error:
        start.plan()
    assert error.value.code is ErrorCode.INVALID_ARGUMENT
    assert 'mode = "router"' in (error.value.hint or "")


def test_a_bare_start_without_router_mode_prints_its_help():
    out = runner.invoke(app, ["start"], prog_name="llmctl")
    assert out.exit_code == 2
    assert "Usage: llmctl start [OPTIONS] {name}" in out.output
    assert "Start a model server in the background." in out.output


def test_a_start_without_router_mode_still_needs_the_model():
    out = runner.invoke(app, ["start", "--json"])
    assert out.exit_code == 2
    assert "Missing argument 'name'." in out.output


def test_a_bare_start_with_a_config_it_cannot_read_prints_its_help():
    config.config_path().write_text("mode = [")
    out = runner.invoke(app, ["start"], prog_name="llmctl")
    assert out.exit_code == 2
    assert "Usage: llmctl start [OPTIONS] {name}" in out.output


@pytest.mark.parametrize("mode", ['"router"', '"both"'])
def test_a_bare_start_with_a_mode_and_a_bad_config_reports_the_config(mode, monkeypatch, capsys):
    path = config.config_path()
    path.write_text(f'mode = {mode}\nport = "x"\n' + path.read_text().replace("port = 8080\n", ""))
    code, stdout, stderr = _main(["start"], monkeypatch, capsys)
    assert (code, stdout) == (5, "")
    assert stderr.startswith("error: bad config file:") and "port" in stderr
    code, stdout, _ = _main(["start", "--json"], monkeypatch, capsys)
    assert (code, json.loads(stdout)["error"]["code"]) == (5, "bad_config")


def test_in_router_mode_the_model_is_optional():
    _router_mode()
    out = runner.invoke(app, ["start", "--help"], prog_name="llmctl")
    assert out.exit_code == 0
    assert "Usage: llmctl start [OPTIONS] [name]" in out.output


def test_the_dry_run_shows_the_router_and_its_presets(monkeypatch, capsys):
    _router_mode()
    code, stdout, _ = _main(["start", "--dry-run"], monkeypatch, capsys)
    assert code == 0
    lines = stdout.splitlines()
    presets_file = config.state_dir() / "presets.ini"
    assert lines[0].endswith(f"--models-preset {presets_file} --host 127.0.0.1 --port 8080")
    assert lines[1] == f"# {presets_file}, written at start:"
    # The presets follow as shell comments, so the output stays a command a shell takes.
    assert all(line.startswith("#") for line in lines[1:])
    assert "#   [qwen]" in lines and "#   ctk = q8_0" in lines and "#" in lines
    assert not presets_file.exists()  # a dry run writes nothing


def test_the_dry_run_json_is_the_router_plan(monkeypatch, capsys):
    _router_mode()
    code, stdout, _ = _main(["start", "--dry-run", "--json"], monkeypatch, capsys)
    assert code == 0
    plan = json.loads(stdout)
    assert plan["mode"] == "router"
    assert [m["name"] for m in plan["models"]] == ["inkling", "qwen", "qwen-q4"]
    assert plan["presets"] == start.plan().presets
    assert RouterPlan.model_validate(plan) == start.plan()


def test_a_record_reads_back_as_the_plan_it_holds():
    _router_mode()
    for plan in (start.plan(), start.plan("qwen")):
        record = Record(plan=plan, started_at="2026-01-01T00:00:00Z")
        again = Record.model_validate_json(record.model_dump_json())
        assert type(again.plan) is type(plan) and again.plan == plan


# ------------------------------------------------------------- the lifecycle


@needs_tmux
def test_start_status_restart_stop_a_router(fake, tmp_path):
    _router_mode()
    started = start.run(timeout=20)
    assert started.state == "running"
    assert isinstance(started.plan, RouterPlan)
    assert started.plan.presets_file.read_text() == started.plan.presets
    assert "[good]\n" in started.plan.presets and "crash = true\n" in started.plan.presets

    current = status.run()
    assert (current.state, current.managed, current.model, current.file, current.ctx) == (
        "running",
        True,
        None,
        None,
        None,
    )
    # A request names its model, and the router loads it.
    reply = server.chat(started.plan.url, {"model": "good", "messages": []})
    assert reply["choices"][0]["message"]["content"] == "I cannot do that."

    # A restart writes the presets again, as they were at the first start.
    started.plan.presets_file.unlink()
    again = restart.run(timeout=20)
    assert (again.state, again.plan) == ("running", started.plan)
    assert started.plan.presets_file.read_text() == started.plan.presets

    stopped = stop.run(timeout=10)
    assert (stopped.was_running, stopped.forced, stopped.model) == (True, False, None)
    assert status.run().state == "stopped"


@needs_tmux
def test_a_router_refuses_a_model_whose_file_is_gone(fake, tmp_path):
    _router_mode()
    _add_model(f'\n[models.gone]\nfile = "{tmp_path / "gone.gguf"}"\n')
    with pytest.raises(LlmctlError, match="model file of 'gone' not found") as error:
        start.run(timeout=20)
    assert error.value.code is ErrorCode.FILE_NOT_FOUND
    assert "model prune" in (error.value.hint or "")
    assert not (config.state_dir() / "presets.ini").exists()
    assert not Controller(config.load()).session.exists()


@needs_tmux
def test_the_cli_starts_a_router_with_no_model(fake, monkeypatch, capsys):
    _router_mode()
    out = runner.invoke(app, ["start", "--timeout", "20"])
    assert out.exit_code == 0, out.output
    words = " ".join(out.stdout.split())
    assert "The router is running" in words
    assert "serving good, broken, mute, deaf. Each loads on the first request" in words

    code, stdout, _ = _main(["start", "--json"], monkeypatch, capsys)
    assert (code, json.loads(stdout)["error"]["code"]) == (4, "already_running")

    out = runner.invoke(app, ["stop", "--json"])
    assert json.loads(out.stdout) == {"was_running": True, "forced": False, "model": None}


def test_the_foreground_router_writes_its_presets_first(monkeypatch):
    _router_mode()
    plan = start.plan()
    # The sample config's files are not on this machine, and nothing must really run.
    monkeypatch.setattr(start, "check_files", lambda plan, label: None)
    monkeypatch.setattr(start.server, "probe", lambda url: None)
    ran = []
    monkeypatch.setattr(start.os, "execv", lambda path, argv: ran.append(argv))
    start.foreground(plan)
    assert ran == [plan.command]
    assert plan.presets_file.read_text() == plan.presets


@needs_tmux
def test_a_running_router_keeps_its_models_from_bench_and_remove(fake):
    _router_mode()
    start.run(timeout=20)
    with pytest.raises(LlmctlError, match="a router is running") as error:
        bench.run("good")
    assert error.value.code is ErrorCode.MODEL_RUNNING
    with pytest.raises(LlmctlError, match="'good' is served by the running router") as error:
        model.remove("good")
    assert error.value.code is ErrorCode.MODEL_RUNNING
    assert "good" in config.load().models


@needs_tmux
def test_bench_tools_refuses_a_router(fake, monkeypatch, capsys):
    _router_mode()
    start.run(timeout=20)
    line = "error: the server is a router; stop it, then 'llmctl start <model>'\n"
    assert _main(["bench", "tools"], monkeypatch, capsys) == (4, "", line)
    (config.state_dir() / "server.json").unlink()  # nor one llmctl did not start
    with pytest.raises(LlmctlError, match="the server is a router") as error:
        bench.tools()
    assert error.value.code is ErrorCode.MODEL_RUNNING


# ---------------------------------------------------------------- status


def _states() -> dict[str, str | None]:
    return {model.name: model.state for model in status.run().models}


@needs_tmux
def test_status_lists_the_models_the_router_has_loaded(fake, monkeypatch, capsys):
    _router_mode()
    plan = start.run(timeout=20).plan
    assert _states() == {
        "good": "unloaded",
        "broken": "unloaded",
        "mute": "unloaded",
        "deaf": "unloaded",
    }
    code, stdout, _ = _main(["status"], monkeypatch, capsys)
    assert code == 0
    assert "loaded:  none yet" in stdout.splitlines()
    assert "models:  good, broken, mute, deaf" in stdout.splitlines()

    server.chat(plan.url, {"model": "mute", "messages": []})
    assert _states()["mute"] == "loaded"
    code, stdout, _ = _main(["status", "--json"], monkeypatch, capsys)
    listed = json.loads(stdout)["models"]
    assert {"name": "mute", "state": "loaded", "exit_code": None} in listed and len(listed) == 4
    code, stdout, _ = _main(["status"], monkeypatch, capsys)
    assert "loaded:  mute" in stdout.splitlines()


@needs_tmux
def test_status_of_a_router_llmctl_did_not_start_lists_its_models(fake):
    _router_mode()
    plan = start.run(timeout=20).plan
    server.chat(plan.url, {"model": "good", "messages": []})
    (config.state_dir() / "server.json").unlink()  # as if another program had started it
    current = status.run()
    assert (current.state, current.managed, current.file, current.ctx) == (
        "running",
        False,
        None,
        None,
    )
    assert [(m.name, m.state) for m in current.models][:2] == [
        ("good", "loaded"),
        ("broken", "unloaded"),
    ]


@needs_tmux
def test_status_of_a_router_still_starting_lists_the_planned_models(fake, monkeypatch):
    _router_mode()
    start.run(timeout=20)
    monkeypatch.setattr(server, "probe", lambda url: None)
    current = status.run()
    assert current.state == "loading"
    assert [(m.name, m.state) for m in current.models] == [
        ("good", None),
        ("broken", None),
        ("mute", None),
        ("deaf", None),
    ]


@needs_tmux
def test_status_of_a_single_server_has_no_models_field(fake, monkeypatch, capsys):
    _router_mode()  # a named model still gets a server of its own
    start.run("good", timeout=20)
    assert status.run().models is None
    code, stdout, _ = _main(["status", "--json"], monkeypatch, capsys)
    assert code == 0 and "models" not in json.loads(stdout)
    code, stdout, _ = _main(["status"], monkeypatch, capsys)
    assert "loaded:" not in stdout and "models:" not in stdout


def test_a_router_that_will_not_list_its_models_lists_none(monkeypatch):
    def answers(url, timeout=2.0):
        if url.endswith("/health"):
            return {"status": "ok"}
        if url.endswith("/props"):
            return {"role": "router", "model_path": "none"}
        raise OSError("refused")

    monkeypatch.setattr(server, "_get", answers)
    assert server.probe("http://x").models == []
    assert server.router_models("http://x") is None


def test_a_model_whose_load_failed_is_listed_with_its_exit_code(monkeypatch):
    def answers(url, timeout=2.0):
        failed = {"value": "unloaded", "failed": True, "exit_code": 1}
        return {
            "data": [
                {"id": "a", "status": failed},
                {"id": "b", "status": {"value": "unloaded", "exit_code": 0}},
                {"id": "c", "status": {"value": "loading"}},
            ]
        }

    monkeypatch.setattr(server, "_get", answers)
    listed = server.router_models("http://x")
    assert [(m.name, m.state, m.exit_code) for m in listed] == [
        ("a", "unloaded", 1),
        ("b", "unloaded", None),
        ("c", "loading", None),
    ]


def test_status_shows_how_each_model_of_a_router_is(capsys):
    current = ServerStatus(
        state="running",
        url="http://x",
        models=[
            RouterModel(name="a", state="unloaded", exit_code=1),
            RouterModel(name="b", state="loading"),
            RouterModel(name="c", state="loaded"),
            RouterModel(name="d", state="unloaded"),
        ],
    )
    views.show_status(current)
    lines = capsys.readouterr().out.splitlines()
    assert "loaded:  c" in lines
    assert "models:  a (failed to load, exit code 1), b (loading), c, d" in lines


def _router_start(state: str) -> StartResult:
    _router_mode()
    plan = start.plan()
    tail = ["option 'x' not recognized in preset 'qwen'"] if state == "failed" else []
    return StartResult(
        state=state, plan=plan, session="llmctl", log_path=Path("/l/server.log"), log_tail=tail
    )


def test_the_start_of_a_router_that_failed_shows_the_log(capsys):
    views.show_start(_router_start("failed"))
    assert capsys.readouterr().out.splitlines() == [
        "The router failed to start. Last log lines:",
        "  option 'x' not recognized in preset 'qwen'",
        "full log: /l/server.log",
    ]


def test_the_start_of_a_router_still_starting_says_where_to_look(capsys):
    views.show_start(_router_start("loading"))
    words = " ".join(capsys.readouterr().out.split())
    assert words == (
        "The router is still starting at http://127.0.0.1:8080. "
        "Check with 'llmctl status' or watch with 'llmctl attach'."
    )


def _child(*code: str) -> subprocess.Popen:
    """A Python process of this one, started once it has run `code`."""
    script = "import sys, time\n" + "\n".join(code) + "\nprint('ready', flush=True)\ntime.sleep(30)"
    child = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline() == "ready\n"
    return child


def test_the_memory_of_the_servers_a_router_starts_is_its_own(monkeypatch):
    # The router holds no model; the servers it starts for its models do, and are no
    # other program. Two of them, so the whole is the sum, not one of them.
    children = [_child("held = b'x' * (64 << 20)") for _ in range(2)]
    try:
        controller = Controller(config.load())
        monkeypatch.setattr(TmuxSession, "pid", lambda self: os.getpid())
        card = GpuInfo(
            cards=[GpuCard(index=0, name="card", used_mib=9000, total_mib=24000)],
            processes=[
                GpuProcess(pid=children[0].pid, name="llama-server", vram_mib=6000),
                GpuProcess(pid=children[1].pid, name="llama-server", vram_mib=2000),
                GpuProcess(pid=os.getppid(), name="other", vram_mib=500),
            ],
        )
        monkeypatch.setattr(gpu, "info", lambda: card)
        resources = controller.resources()
        assert resources.vram_mib == 8000
        assert [p.name for p in resources.others] == ["other"]
        assert resources.ram_mib >= gpu.total_rss_mib([os.getpid()]) + 2 * 64
    finally:
        for child in children:
            child.terminate()
            child.wait()


def test_a_family_is_a_process_and_all_it_started():
    child = _child("import subprocess", "grand = subprocess.Popen(['sleep', '30'])")
    grandchildren = gpu.family(child.pid) - {child.pid}
    try:
        assert len(grandchildren) == 1
        assert {child.pid, *grandchildren} <= gpu.family(os.getpid())
        assert gpu.family(child.pid) & {os.getpid()} == set()
        assert gpu.family(2**22 + 1) == {2**22 + 1}  # no such process: itself alone
    finally:
        for pid in grandchildren:
            os.kill(pid, signal.SIGTERM)
        child.terminate()
        child.wait()


def test_the_parent_is_read_past_a_name_that_holds_parentheses():
    child = _child("open('/proc/self/comm', 'w').write('a) b 1 (c')")
    try:
        assert Path(f"/proc/{child.pid}/comm").read_text() == "a) b 1 (c\n"
        assert gpu._parent(child.pid) == os.getpid()
    finally:
        child.terminate()
        child.wait()


# --------------------------------------------------------------- harnesses


@needs_tmux
def test_a_harness_picks_one_of_the_routers_models_by_name(fake, monkeypatch, capsys):
    _router_mode()
    start.run(timeout=20)
    env = harness.env(model="mute")
    assert (env.model, env.variables["OPENAI_MODEL"]) == ("mute", "mute")
    assert env.url == f"http://127.0.0.1:{fake}/v1"
    assert harness.resolve(["qwen"], env)[-2:] == ["--model", "mute"]

    code, stdout, _ = _main(["harness", "env", "--model", "good", "--json"], monkeypatch, capsys)
    assert (code, json.loads(stdout)["model"]) == (0, "good")


@needs_tmux
def test_a_router_needs_the_model_named(fake, monkeypatch, capsys):
    _router_mode()
    start.run(timeout=20)
    with pytest.raises(LlmctlError, match="name one with --model") as error:
        harness.env()
    assert error.value.code is ErrorCode.INVALID_ARGUMENT
    assert error.value.hint == "its models: good, broken, mute, deaf"
    with pytest.raises(LlmctlError, match="the router has no model 'qwen'") as error:
        harness.env(model="qwen")
    assert error.value.code is ErrorCode.MODEL_NOT_FOUND

    code, stdout, _ = _main(["harness", "ask", "agent", "do it", "--json"], monkeypatch, capsys)
    assert (code, json.loads(stdout)["error"]["code"]) == (2, "invalid_argument")


@needs_tmux
def test_a_harness_task_goes_to_the_model_named(fake, tmp_path):
    _router_mode()
    agent = tmp_path / "fake-agent"
    _add_model(f'\n[harnesses.named]\ncommand = ["{agent}", "-m", "{{model}}"]\nask = []\n')
    start.run(timeout=20)
    outcome = harness.ask("named", "do it", model="good")
    assert outcome.state == "done"
    assert jobs.load(outcome.job).command[1:3] == ["-m", "good"]


@needs_tmux
def test_a_harness_open_with_one_model_is_not_reported_as_another(
    fake, tmp_path, monkeypatch, capsys
):
    _router_mode()
    _add_model('\n[harnesses.nap]\ncommand = ["sh", "-c", "sleep 60", "{model}"]\n')
    start.run(timeout=20)
    monkeypatch.chdir(tmp_path)
    opened = harness.run(["nap"], model="good", attach=False)
    assert (opened.created, opened.command) == (True, ["sh", "-c", "sleep 60", "good"])

    # The session runs what it was opened with: asked for more words, that is still what
    # it reports; asked for another model, it refuses and keeps running the first.
    again = harness.run(["nap", "more"], model="good", attach=False)
    assert (again.created, again.command) == (False, opened.command)
    argv = ["harness", "run", "-m", "mute", "-d", "nap"]
    line = "error: harness 'nap' runs model 'good'; 'llmctl harness stop nap' first\n"
    assert _main(argv, monkeypatch, capsys) == (4, "", line)
    code, stdout, _ = _main([*argv[:-1], "--json", "nap"], monkeypatch, capsys)
    assert (code, json.loads(stdout)["error"]["code"]) == (4, "already_running")
    running = TmuxSession(name=opened.session)._run(
        "list-panes", "-t", f"={opened.session}", "-F", "#{pane_start_command}"
    )
    assert running.stdout.strip() == 'sh -c "sleep 60" good'

    harness.stop("nap")
    assert harness.run(["nap"], model="mute", attach=False).command[-1] == "mute"


@needs_tmux
def test_a_harness_session_llmctl_did_not_open_is_not_taken_for_a_model(
    fake, tmp_path, monkeypatch
):
    start.run("good", timeout=20)
    monkeypatch.chdir(tmp_path)
    _add_model('\n[harnesses.nap]\ncommand = ["sleep", "60"]\n')
    session = harnesses.session_for(config.load(), "nap")
    session.create(["sleep", "60"])  # as by hand, or by an llmctl that kept no record

    # A run that asks for no model attaches to it, as before the record was kept.
    again = harness.run(["nap"], attach=False)
    assert (again.created, again.command) == (False, ["sleep", "60"])
    # One that asks for a model cannot be shown that the session runs it.
    with pytest.raises(LlmctlError, match="no record of what harness 'nap' runs") as error:
        harness.run(["nap"], model="good", attach=False)
    assert error.value.code is ErrorCode.ALREADY_RUNNING
    assert error.value.hint == f"'tmux attach -t {session.name}' or 'llmctl harness stop nap'"
    assert session.exists()


@needs_tmux
def test_a_harness_session_is_never_found_without_its_record(fake, tmp_path, monkeypatch):
    _router_mode()
    _add_model('\n[harnesses.nap]\ncommand = ["sh", "-c", "sleep 60", "{model}"]\n')
    start.run(timeout=20)
    monkeypatch.chdir(tmp_path)
    real_run = TmuxSession._run
    second: list = []

    def run_between(self, *args):
        result = real_run(self, *args)
        if args[0] == "new-session" and not second:
            # A second run of the same model arrives right after the session is made.
            second.append(None)  # once: the second run makes no session of its own
            second[0] = harness.run(["nap"], model="good", attach=False)
        return result

    monkeypatch.setattr(TmuxSession, "_run", run_between)
    first = harness.run(["nap"], model="good", attach=False)
    assert first.created
    assert (second[0].created, second[0].command) == (False, first.command)


@needs_tmux
@pytest.mark.parametrize(
    "word",
    [
        # Each quote is two characters in the record: the command fits tmux, the record not.
        pytest.param('"' * 9000, id="too-long"),
        # Fewer characters than the limit, but three bytes each: tmux counts bytes.
        pytest.param("\u5b57" * 3000, id="too-many-bytes"),
        # A file name that is not UTF-8, as Python gives it: JSON cannot hold it.
        pytest.param(b"caf\xe9.py".decode(errors="surrogateescape"), id="not-utf-8"),
    ],
)
def test_a_harness_whose_command_cannot_be_kept_still_opens(fake, tmp_path, monkeypatch, word):
    _router_mode()
    _add_model('\n[harnesses.nap]\ncommand = ["sh", "-c", "sleep 60", "{model}"]\n')
    start.run(timeout=20)
    monkeypatch.chdir(tmp_path)
    opened = harness.run(["nap", word], model="good", attach=False)
    assert opened.created
    session = TmuxSession(name=opened.session)
    assert json.loads(session.tag("llmctl-harness")) == {"model": "good", "command": None}

    # The model is still kept: the same model attaches, another is refused.
    again = harness.run(["nap", word], model="good", attach=False)
    assert (again.created, again.command) == (False, opened.command)
    with pytest.raises(LlmctlError, match="harness 'nap' runs model 'good'"):
        harness.run(["nap"], model="mute", attach=False)
    assert session.exists()


@needs_tmux
def test_a_server_of_one_model_takes_its_own_name_only(fake):
    start.run("good", timeout=20)
    assert harness.env().model == "fake-model"  # as before: the id the server lists
    assert harness.env(model="good").model == "fake-model"
    with pytest.raises(LlmctlError, match="the server serves 'fake-model', not 'mute'") as error:
        harness.env(model="mute")
    assert error.value.code is ErrorCode.MODEL_NOT_FOUND
