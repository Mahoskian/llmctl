# Run `just` to list the recipes.

default:
    @just --list

# The install is editable: code changes need no reinstall, a changed dependency does.
# Force-reinstall the `llmctl` command from a checkout (`just install <path>`).
install path=".":
    uv tool install --editable {{ path }} --force

# Remove the installed `llmctl` command.
uninstall:
    uv tool uninstall llmctl

# Bring the project's own environment in line with uv.lock.
sync:
    uv sync

# Everything CI runs, in CI's order.
check:
    uv sync --locked
    uv run ruff check .
    uv run ruff format --check .
    uv run pytest -q

# Lint only.
lint:
    uv run ruff check .
    uv run ruff format --check .

# Fix what ruff can fix, then format.
fmt:
    uv run ruff check --fix .
    uv run ruff format .

# Run the tests; extra arguments go to pytest (`just test -k router -x`).
test *args:
    uv run pytest -q {{ args }}

# Run llmctl from this checkout without installing it (`just run status --json`).
run *args:
    uv run llmctl {{ args }}
