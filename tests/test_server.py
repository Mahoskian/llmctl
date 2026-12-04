"""Config, planning and the command-line contract -- nothing here starts a server."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest
from typer.testing import CliRunner

import llmctl
from llmctl.cli import app, main
from llmctl.commands import model, start, status
from llmctl.core import config
from llmctl.core.controller import Controller
from llmctl.core.models import LlmctlError, ModelList, ServePlan, ServerStatus

runner = CliRunner()


def _value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_config_parses_and_expands_home():
    cfg = config.load()
    assert {"inkling", "qwen", "qwen-q4"} <= set(cfg.models)
    assert cfg.session == "llmctl"
    assert "~" not in str(cfg.server)
    assert "~" not in str(cfg.models["inkling"].file)


def test_first_run_writes_a_default_config_with_no_models():
    config.config_path().unlink()
    cfg = config.load()
    assert config.config_path().read_text() == config.DEFAULT_CONFIG
    assert cfg.models == {} and cfg.session == "llmctl"


def test_server_is_found_on_path_or_taken_from_the_environment(tmp_path, monkeypatch):
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert config.parse(config.DEFAULT_CONFIG).server == binary
    monkeypatch.setenv("PATH", "")
    assert str(config.parse(config.DEFAULT_CONFIG).server) == "llama-server"
    monkeypatch.setenv("LLMCTL_SERVER", "~/elsewhere/llama-server")
    assert config.parse('server = "/bin/true"').server == (
        config.Path("~/elsewhere/llama-server").expanduser()
    )


def test_config_without_session_gets_the_default():
    assert config.parse('server = "/bin/true"').session == "llmctl"


def test_list_run_returns_model():
    result = model.list_()
    assert isinstance(result, ModelList)
    assert [m.name for m in result.models] == ["inkling", "qwen", "qwen-q4"]
    assert result.config_path.exists()


def test_plan_uses_model_defaults():
    plan = start.plan("inkling")
    assert isinstance(plan, ServePlan)
    assert (plan.ctx, plan.port, plan.headroom, plan.vision) == (131072, 8080, 1024, False)
    assert plan.url == "http://127.0.0.1:8080"
    assert _value(plan.command, "-c") == "131072"
    assert _value(plan.command, "-fitt") == "1024"
    assert _value(plan.command, "--alias") == "inkling"
    assert "--no-op-offload" in plan.command
    assert "--no-mmproj" in plan.command and "--mmproj" not in plan.command


def test_plan_overrides_win():
    plan = start.plan("qwen", ctx=32768, port=9000, host="0.0.0.0", headroom=2048, vision=True)
    assert _value(plan.command, "-c") == "32768"
    assert _value(plan.command, "--port") == "9000"
    assert _value(plan.command, "--host") == "0.0.0.0"
    assert _value(plan.command, "-fitt") == "2048"
    assert "--mmproj" in plan.command and "--no-mmproj" not in plan.command


def test_zero_headroom_is_respected():
    assert start.plan("qwen", headroom=0).headroom == 0


def _add_model(text: str) -> None:
    path = config.config_path()
    path.write_text(path.read_text() + text)


def test_one_slot_by_default():
    plan = start.plan("qwen")
    assert (plan.parallel, plan.slot_ctx) == (1, 65536)
    assert _value(plan.command, "--parallel") == "1"
    assert plan.command.count("--parallel") == 1


def test_parallel_comes_from_the_model_and_the_flag_wins():
    _add_model('\n[models.multi]\nfile = "~/m.gguf"\nctx = 65536\nparallel = 4\n')
    plan = start.plan("multi")
    assert (plan.parallel, plan.slot_ctx) == (4, 16384)
    assert _value(plan.command, "--parallel") == "4"

    plan = start.plan("multi", parallel=2, ctx=10000)
    assert (plan.parallel, plan.ctx, plan.slot_ctx) == (2, 10000, 5000)
    assert _value(plan.command, "--parallel") == "2"
    assert start.plan("qwen", parallel=3).parallel == 3  # the flag needs no setting


def _main(argv, monkeypatch, capsys) -> tuple[int, str, str]:
    """Run `llmctl argv` as the installed command does: exit code, stdout, stderr."""
    monkeypatch.setattr("sys.argv", ["llmctl", *argv])
    with pytest.raises(SystemExit) as exit_info:
        main()
    out = capsys.readouterr()
    return exit_info.value.code, out.out, out.err


@pytest.mark.parametrize("value", [0, -2])
def test_a_parallel_flag_below_one_is_refused(value, monkeypatch, capsys):
    message = f"parallel must be 1 or more, not {value}"
    with pytest.raises(LlmctlError) as info:
        start.plan("qwen", parallel=value)
    assert (info.value.code, info.value.message) == ("invalid_argument", message)

    argv = ["start", "qwen", f"--parallel={value}", "--dry-run"]
    assert _main(argv, monkeypatch, capsys) == (2, "", f"error: {message}\n")
    code, stdout, _ = _main([*argv, "--json"], monkeypatch, capsys)
    assert (code, json.loads(stdout)["error"]["code"]) == (2, "invalid_argument")


@pytest.mark.parametrize("value", [0, -1])
def test_a_parallel_setting_below_one_is_refused(value, monkeypatch, capsys):
    _add_model(f'\n[models.multi]\nfile = "~/m.gguf"\nparallel = {value}\n')
    message = f"bad config file: model 'multi' has parallel = {value}; it must be 1 or more"
    with pytest.raises(LlmctlError) as info:
        config.load()
    assert (info.value.code, info.value.message) == ("bad_config", message)
    # The flag would win, but the file is still wrong, as it is for any other command.
    argv = ["start", "multi", "--parallel", "2", "--dry-run"]
    assert _main(argv, monkeypatch, capsys) == (5, "", f"error: {message}\n")


def test_slots_that_would_get_no_context_are_refused(monkeypatch, capsys):
    with pytest.raises(LlmctlError) as info:
        start.plan("qwen", parallel=65537)
    assert (info.value.code, info.value.message, info.value.hint) == (
        "invalid_argument",
        "65537 slots cannot share 65536 tokens",
        "use fewer or a larger --ctx",
    )
    argv = ["start", "qwen", "--ctx", "1000", "--parallel", "1001", "--dry-run"]
    line = "error: 1001 slots cannot share 1000 tokens; use fewer or a larger --ctx\n"
    assert _main(argv, monkeypatch, capsys) == (2, "", line)
    assert start.plan("qwen", parallel=65536).slot_ctx == 1  # one token each is still a share


def test_a_model_that_sets_its_own_context_shows_no_share_of_it():
    _add_model('\n[models.own]\nfile = "~/m.gguf"\nctx = 0\nparallel = 2\n')
    plan = start.plan("own")
    assert (plan.ctx, plan.parallel, plan.slot_ctx) == (0, 2, None)
    out = runner.invoke(app, ["start", "own", "--dry-run"])
    assert out.stdout.splitlines()[1] == "# 2 slots, each with an equal share of the context"
    document = json.loads(runner.invoke(app, ["start", "own", "--dry-run", "--json"]).stdout)
    assert (document["ctx"], document["parallel"], document["slot_ctx"]) == (0, 2, None)


def test_a_negative_ctx_gives_slots_no_share():
    plan = start.plan("qwen", ctx=-5, parallel=2)
    assert (plan.ctx, plan.parallel, plan.slot_ctx) == (-5, 2, None)
    out = runner.invoke(app, ["start", "qwen", "--ctx", "-5", "--parallel", "2", "--dry-run"])
    assert out.exit_code == 0
    assert out.stdout.splitlines()[1] == "# 2 slots, each with an equal share of the context"


def test_the_dry_run_shows_the_context_of_each_slot():
    one = runner.invoke(app, ["start", "qwen", "--dry-run"])
    assert one.exit_code == 0
    assert one.stdout == shlex.join(start.plan("qwen").command) + "\n"  # as before slots

    two = runner.invoke(app, ["start", "qwen", "--parallel", "2", "--dry-run"])
    assert two.exit_code == 0
    command, note = two.stdout.splitlines()
    assert command == shlex.join(start.plan("qwen", parallel=2).command)
    assert note == "# 2 slots, 32,768 tokens of context each"

    out = runner.invoke(app, ["start", "qwen", "--parallel", "2", "--dry-run", "--json"])
    assert json.loads(out.stdout) | {"command": None} == {
        **start.plan("qwen", parallel=2).model_dump(mode="json"),
        "command": None,
        "parallel": 2,
        "slot_ctx": 32768,
    }


def test_the_record_of_a_server_started_before_slots_still_loads():
    plan = start.plan("qwen").model_dump(mode="json")
    del plan["parallel"], plan["slot_ctx"]
    state = config.state_dir() / "server.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"plan": plan, "started_at": "2026-01-01T00:00:00Z"}))
    record = Controller(config.load()).record()
    assert record is not None
    assert (record.plan.parallel, record.plan.slot_ctx) == (1, 65536)


def test_the_record_of_a_server_with_no_slots_does_not_load():
    # Only a hand edit writes one; it reads as an unreadable record instead of failing later.
    plan = start.plan("qwen").model_dump(mode="json") | {"parallel": 0}
    state = config.state_dir() / "server.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"plan": plan, "started_at": "2026-01-01T00:00:00Z"}))
    assert Controller(config.load()).record() is None


def test_unknown_model():
    with pytest.raises(LlmctlError, match="unknown model"):
        start.plan("nope")
    with pytest.raises(LlmctlError, match="unknown model"):
        start.run("nope")


def test_status_when_nothing_listens():
    result = status.run(host="127.0.0.1", port=1)
    assert isinstance(result, ServerStatus)
    assert (result.state, result.managed) == ("stopped", False)


def test_cli_json_matches_run():
    out = runner.invoke(app, ["start", "qwen-q4", "--ctx", "16384", "--dry-run", "--json"])
    assert out.exit_code == 0
    assert ServePlan.model_validate(json.loads(out.stdout)) == start.plan("qwen-q4", ctx=16384)

    out = runner.invoke(app, ["model", "list", "--json"])
    assert out.exit_code == 0
    assert ModelList.model_validate(json.loads(out.stdout)) == model.list_()


def test_cli_status_json_exits_nonzero_when_down():
    out = runner.invoke(app, ["status", "--port", "1", "--json"])
    assert out.exit_code == 1
    assert json.loads(out.stdout)["state"] == "stopped"


def test_cli_pretty_output_is_not_json():
    out = runner.invoke(app, ["model", "list"])
    assert out.exit_code == 0
    assert "inkling" in out.stdout
    with pytest.raises(json.JSONDecodeError):
        json.loads(out.stdout)


def test_main_turns_errors_into_one_line(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["llmctl", "start", "nope", "--dry-run"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 3
    captured = capsys.readouterr()
    assert "unknown model" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("group", ["model", "bench", "harness"])
def test_a_bare_group_prints_its_help(group):
    out = runner.invoke(app, [group])
    assert "Usage:" in out.output
    assert f"llmctl {group}" in out.output.replace("root", "llmctl")


def test_version_prints_the_installed_version():
    out = runner.invoke(app, ["--version"])
    assert (out.exit_code, out.stdout) == (0, f"llmctl {version('llmctl')}\n")


def test_a_source_tree_with_no_installed_metadata_still_imports(tmp_path):
    shutil.copytree(Path(llmctl.__file__).parent, tmp_path / "llmctl")
    # -S leaves out site-packages, where the installed metadata lives.
    out = subprocess.run(
        [sys.executable, "-S", "-c", "import llmctl; print(llmctl.__version__)"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert (out.returncode, out.stdout) == (0, "0+unknown\n"), out.stderr


def test_old_flat_names_are_gone():
    for old in ("list", "check", "benchmarks", "env", "run", "add", "scan"):
        assert runner.invoke(app, [old]).exit_code == 2, old


def test_root_help_shows_the_verb_tree():
    for args in ([], ["--help"]):
        lines = runner.invoke(app, args, prog_name="llmctl").output.splitlines()
        assert max(len(line) for line in lines) <= 80
        assert any("Usage: llmctl <verb> [<sub-verb>] [OPTIONS]" in line for line in lines)

        # Split the boxed output back into panels: title -> first word(s) of each row.
        panels: dict[str, list[str]] = {}
        for line in lines:
            if line.startswith("╭─ "):
                title = line[3:].split(" ─")[0]
                panels[title] = []
            elif line.startswith("│ ") and line[2] != " ":  # not a wrapped continuation
                words = line.strip("│ ").split()
                panels[title].append(" ".join(words[:2]) if words[0] in "├└" else words[0])
        assert list(panels) == [
            "Options",
            "Server",
            "model · The models llmctl knows about",
            "bench · Measure models and keep the results",
            "harness · Open an agent harness against the running server",
        ]
        server = ["start", "stop", "restart", "status", "attach", "logs", "schema"]
        assert panels["Server"] == server
        assert panels["model · The models llmctl knows about"] == [
            "├ list",
            "├ add",
            "├ scan",
            "├ remove",
            "└ prune",
        ]
        assert panels["bench · Measure models and keep the results"] == [
            "├ run",
            "├ history",
            "└ tools",
        ]
        assert panels["harness · Open an agent harness against the running server"] == [
            "├ list",
            "├ run",
            "├ stop",
            "├ ask",
            "├ result",
            "├ jobs",
            "├ cancel",
            "├ env",
            "├ add",
            "├ remove",
            "└ prune",
        ]
