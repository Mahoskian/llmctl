# llmctl

Launch and inspect local [llama.cpp](https://github.com/ggml-org/llama.cpp) model servers from one command line.

`llmctl` runs `llama-server` in a tmux session, tracks what is loaded, benchmarks
models, and points coding agents (Qwen Code, aider, or your own) at the running server.

## Install

```sh
uv tool install --editable .
```

Needs Python 3.12+, `tmux`, and a built `llama-server`. `nvidia-smi` is optional
(used for VRAM figures).

## Usage

**Server**

```sh
llmctl start qwen --ctx 32768     # start in the background, wait until loaded
llmctl status                     # state, model, context, uptime, RAM and VRAM
llmctl attach                     # watch it live (detach with Ctrl-b d)
llmctl logs -f                    # the log file; survives a crash
llmctl restart                    # same settings again
llmctl stop
```

**Models**

```sh
llmctl model list                 # configured models
llmctl model scan --add           # register new files from LM Studio's folder
llmctl model add path/to/m.gguf --name mymodel
llmctl model remove mymodel       # --delete-files also deletes it from disk
llmctl model prune                # drop entries whose file is gone
```

**Benchmarks**

```sh
llmctl bench run qwen             # speed, memory and tool-call check; result is saved
llmctl bench history              # saved results side by side
llmctl bench tools                # can the running model make a tool call
```

**Agent harnesses**

```sh
llmctl harness run qwen           # open Qwen Code in tmux, in this directory
llmctl harness list               # known harnesses, and which are open
llmctl harness stop qwen

llmctl harness ask qwen "fix the bug in calc.py"   # one task, headless; prints the answer
llmctl harness ask qwen -r <job> "now add a test"  # continue that conversation
llmctl harness ask qwen -d "long task"             # detached; returns a job id
llmctl harness result <job> --wait                 # its state and answer
llmctl harness ask qwen --stream "long task"       # each event as a JSON line, the result last
llmctl harness result <job> --follow               # the same for a task already started
llmctl harness jobs                                # recent tasks
llmctl harness jobs prune                          # remove finished tasks over 30 days old
llmctl harness jobs prune --days 7                 # ... or over 7; running ones always stay

llmctl harness add mine my-agent --url {url} --model {model}
llmctl harness run -- <command>   # any other command, with the variables set
eval "$(llmctl harness env)"      # or just the variables: OPENAI_BASE_URL etc.
```

`model`, `bench` and `harness` run bare print their help.

## Scripting

Every command takes `--json`, and every command is also a plain function that
returns a pydantic model:

```python
from llmctl.commands import start, status

result = start.run("qwen", ctx=32768)  # StartResult
status.run().state  # "running"
```

Under `--json` a failure prints `{"error": {"code": ..., "message": ..., "hint": ...}}`
on stdout in place of the result, and the one-line error on stderr as usual. The
code is stable, and the exit code is that of its class (see `llmctl/core/errors.py`).
A command whose result itself reports the failure (a server that did not start, a
harness job that failed, a tool check that did not pass, `status` with no server up)
prints that result and exits 1, with no error document.

`llmctl schema` prints one JSON document that describes all of this: for each
command (`"model list"`), the JSON schema of what it prints under `--json`, or null
for one with no `--json` (`attach`); the schema of the error document; the exit code
of each error code; and what each exit code means. Each schema names the draft it
follows (2020-12) in its `$schema` key. `llmctl --version` prints the
version, which the document also holds.

`harness ask --stream` and `harness result --follow` print JSON lines instead of
one document, with or without `--json`: first `{"job": "<id>"}`, the job to
cancel or follow again; then `{"event": {...}}` for each event of the harness's
output as it is written (as the harness printed it, or
`{"type": "text", "text": <line>}` for a text harness), then `{"result": {...}}`
once the task is over. A failure ends the stream with the error document on one
line. `--follow` starts from the first event, so it can be run at any time. If
the reader of `ask --stream` goes away (`| head -n 1`), the task is stopped with
all it started, as Ctrl-C, `kill` or a closed terminal (unless under `nohup`)
stops it; with `--detach`, `--stream` starts the task in tmux and follows it,
and stopping the stream leaves the task running. A task streamed in the
foreground has no terminal: a program in it that prompts there (ssh, sudo)
fails at once instead of waiting. The schema document lists these under
`streams`: each command's option and the schema of a line.

## Configuration

| What | Where |
| --- | --- |
| Server path, port, models, custom harnesses | `~/.config/llmctl/config.toml` (created on first run) |
| Log, running-server record, harness jobs | `~/.local/state/llmctl/` |

`llama-server` is looked up on `PATH` by default. To use a specific build, set
`server` in the config or export `LLMCTL_SERVER=/path/to/llama-server`. A fresh
config has no models: register them with `llmctl model scan --add` or
`llmctl model add`. `XDG_CONFIG_HOME` and `XDG_STATE_HOME` are respected.

`harness ask` reads a harness's output as stream-json events (what Qwen Code
prints) unless its `[harnesses.<name>]` table sets `output = "text"`, which takes
the whole output as the answer. Any other value is read as text.

`harness ask` warns when another job is still running on the same server, and
names it: jobs that share a slot (a server llmctl starts has one) take turns, and
each turn re-evaluates the prompt the other's turn pushed out of the cache. The
warning is in the result's `warnings` under `--json`.

## Development

```sh
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

CI runs the same checks on every pull request and on pushes to `main`, with
`uv sync --locked`, which fails when `uv.lock` no longer matches `pyproject.toml`.
The tests that launch the stand-in server skip when `tmux` is not installed; CI
installs it so they run.

Layout: `commands/` holds one function per verb plus a thin typer wrapper,
`core/` holds the logic and never prints, `ui/` renders results for people.

## License

[MIT](LICENSE)
