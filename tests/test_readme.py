"""The README's claims about the machine interface, held to the code they describe."""

from __future__ import annotations

from pathlib import Path

from llmctl.core.errors import ErrorCode, ExitCode

README = (Path(__file__).parent.parent / "README.md").read_text()
TABLE_HEADER = "| Exit | Meaning | Error codes |"


def readme_table(header: str) -> list[str]:
    """The rows of the README table under `header`, separator line left out."""
    lines = README.splitlines()
    start = lines.index(header) + 2
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append(line)
    return rows


def test_the_exit_code_table_matches_errors_py():
    expected = [
        f"| {int(exit_code)} | {exit_code.meaning} | "
        + ", ".join(f"`{code.value}`" for code in ErrorCode if code.exit_code is exit_code)
        + " |"
        for exit_code in ExitCode
    ]
    assert readme_table(TABLE_HEADER) == expected


def test_the_commands_without_json_are_the_ones_the_readme_names(machine_interface):
    without = [path for path, schema in machine_interface["commands"].items() if schema is None]
    assert without == ["attach"]
    assert "Every command but `attach` takes `--json`" in README


def test_the_streaming_options_are_the_ones_the_readme_names(machine_interface):
    options = {path: stream["option"] for path, stream in machine_interface["streams"].items()}
    assert options == {"harness ask": "--stream", "harness result": "--follow"}
    assert "`harness ask --stream` and `harness result --follow` print JSON lines" in README


def test_the_gpu_fields_the_readme_names_are_in_the_status_schema(machine_interface):
    status = machine_interface["commands"]["status"]["$defs"]
    for field in ("gpu_used_mib", "gpu_total_mib", "gpus", "vram_mib"):
        assert f"`resources.{field}`" in README
        assert field in status["Resources"]["properties"]
    card = "(`index`, `name`, `used_mib`, `total_mib`)"
    assert card in README
    assert list(status["GpuCard"]["properties"]) == ["index", "name", "used_mib", "total_mib"]


def test_the_slot_fields_the_readme_names_are_in_the_plan_and_status_schemas(machine_interface):
    commands = machine_interface["commands"]
    plan = commands["start"]["$defs"]["ServePlan"]["properties"]
    status = commands["status"]["properties"]
    for field in ("parallel", "slot_ctx", "ctx"):
        assert f"`{field}`" in README
        assert field in plan and field in status
    assert "`parallel = 2` in a model's `[models.<name>]` table" in README
    assert "`llmctl start <model> --parallel 2`, which wins over the setting" in README


def test_the_router_fields_the_readme_names_are_in_the_plan_and_status_schemas(
    machine_interface,
):
    commands = machine_interface["commands"]
    listed = commands["status"]["$defs"]["RouterModel"]["properties"]
    text = " ".join(README.split())  # the phrases may break across lines
    assert "`models` holds each one's `name` and `state`" in text
    assert "an `exit_code` once a load of it has failed" in text
    assert list(listed) == ["name", "state", "exit_code"]
    assert "models" in commands["status"]["properties"]
    assert "models" not in commands["status"]["required"]  # left out for one model
    assert '`mode = "router"` at the top of the config' in text
    assert "presets" in commands["start"]["$defs"]["RouterPlan"]["properties"]
