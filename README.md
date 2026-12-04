# llmctl

Launch and inspect local [llama.cpp](https://github.com/ggml-org/llama.cpp) model servers from one command line.

`llmctl` runs `llama-server` in a tmux session, tracks what is loaded, benchmarks
models, and points coding agents (Qwen Code, aider, or your own) at the running server.

## Install

```sh
uv tool install --editable .
```

Needs Python 3.12+, `tmux`, and a built `llama-server`. `nvidia-smi` is optional
(used for VRAM figures, over every NVIDIA card).

## Usage

**Server**

```sh
llmctl start qwen --ctx 32768     # start in the background, wait until loaded
llmctl start qwen --parallel 2    # serve two requests at once, each with half the context
llmctl start                      # with mode = "router": every model, from one server
llmctl status                     # state, model, context, uptime, RAM and VRAM
llmctl attach                     # watch it live (detach with Ctrl-b d)
llmctl logs -f                    # the log file; survives a crash
llmctl restart                    # same settings again
llmctl stop
```

The VRAM figures cover every NVIDIA card; `status` adds a line per card when there
is more than one. In `status --json`, `resources.gpu_used_mib` and
`resources.gpu_total_mib` are the totals over the cards, `resources.gpus` lists each
card (`index`, `name`, `used_mib`, `total_mib`), and `resources.vram_mib` is what the
server holds on all of them. Without `nvidia-smi`, or when it fails, these are null
and `gpus` is empty, as are `vram_mib` and `other_vram_mib` in `bench run --json`;
no command fails for it.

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
llmctl harness ask qwen --stream "long task"       # the job, each event, the result: JSON lines
llmctl harness result <job> --follow               # the same for a task already started
llmctl harness jobs                                # recent tasks
llmctl harness jobs prune                          # remove finished tasks over 30 days old
llmctl harness jobs prune --days 7                 # ... or over 7; running ones always stay

llmctl harness run -m qwen-q4 qwen  # against a router: the model its requests are for
llmctl harness add mine my-agent --url {url} --model {model}
llmctl harness run -- <command>   # any other command, with the variables set
eval "$(llmctl harness env)"      # or just the variables: OPENAI_BASE_URL etc.
```

`model`, `bench` and `harness` run bare print their help.

## Scripting

Every command but `attach` takes `--json` and prints its result as one JSON document
on stdout (`harness run` with `-d` only; `logs -f` hands over to `tail`). Each is
also a plain function that returns that result as a pydantic model:

```python
from llmctl.commands import start, status

result = start.run("qwen", ctx=32768)  # StartResult
status.run().state  # "running"
```

**Errors.** Under `--json` a failure prints an error document on stdout in place of
the result, and its one-line message on stderr as usual. The `code` is stable and
decides the exit code:

```sh
$ llmctl harness result nosuch --json 2>/dev/null; echo $?
{
  "error": {
    "code": "job_not_found",
    "message": "unknown job 'nosuch'",
    "hint": "see 'llmctl harness jobs'"
  }
}
3
```

A command whose result reports the failure itself (a server that did not start, a
failed harness job, a tool check that did not pass, `status` with no server up)
prints that result and exits 1, with no error document. A bad option or argument
exits 2 with typer's usage message and no error document.

| Exit | Meaning | Error codes |
| --- | --- | --- |
| 1 | the operation ran and failed | `start_failed`, `request_failed` |
| 2 | usage: it never ran; a bad option or argument (typer's own errors), a bad value, or something the harness cannot do | `invalid_argument`, `unsupported` |
| 3 | not found: a model, harness, job or file | `model_not_found`, `harness_not_found`, `job_not_found`, `file_not_found` |
| 4 | wrong state: something is already running, or nothing is | `already_running`, `not_running`, `still_loading`, `model_running`, `port_in_use`, `already_exists`, `no_conversation` |
| 5 | environment or config: tmux, llama-server, a program or the config file | `server_not_found`, `command_not_found`, `tmux_failed`, `bad_config` |

**`llmctl schema`** prints all of this as one JSON document: `commands`, the JSON
schema of each command's `--json` output (null for `attach`); `streams`, below;
`error`, the schema of the error document; `error_codes`, each code's exit code;
`exit_codes`, the table above; and `version`, which `llmctl --version` also prints.
Each schema names its draft (2020-12) in `$schema`.

```sh
$ llmctl schema | jq '.error_codes.job_not_found'
3
```

**Streams.** `harness ask --stream` and `harness result --follow` print JSON lines,
with or without `--json`: first `{"job": "<id>"}`, the job to follow (or with `-d`,
to cancel); then `{"event": {...}}` per event as the harness writes it (a text
harness's lines as `{"type": "text", "text": <line>}`); last, once the task is over,
`{"result": {...}}` as `--json` prints it. A failure ends the stream with the error
document on one line.

```sh
$ llmctl harness ask qwen --stream "add a test for calc.py"
{"job":"4dafed"}
{"event":{"type":"system","subtype":"init","session_id":"91f12eda-..."}}
{"event":{"type":"assistant","message":{"content":[{"type":"text","text":"working"}]}}}
{"event":{"type":"result","subtype":"success","is_error":false,...}}
{"result":{"job":"4dafed","harness":"qwen","state":"done","ok":true,...}}
```

`--follow` starts from the first event, even on a task started earlier or over:

```sh
$ job=$(llmctl harness ask qwen -d "add a test for calc.py" --json | jq -r .job)
$ llmctl harness result "$job" --follow | jq -c '.job // .event.type // .result.state'
"96ac7b"
"system"
"assistant"
"result"
"done"
```

`ask --stream` runs the task in the foreground: when its reader goes away
(`| head -n 1`), or on Ctrl-C, `kill` or a closed terminal (unless under `nohup`),
the task is stopped with all it started. The task has no terminal, so a program in
it that prompts (ssh, sudo) fails at once. With `-d`, `--stream` starts the task in
tmux and follows it, and stopping the stream leaves the task running.

## Configuration

| What | Where |
| --- | --- |
| Server path, port, models, custom harnesses | `~/.config/llmctl/config.toml` (created on first run) |
| Log, running-server record, router presets, harness jobs | `~/.local/state/llmctl/` |

`llama-server` is looked up on `PATH` by default. To use a specific build, set
`server` in the config or export `LLMCTL_SERVER=/path/to/llama-server`. A fresh
config has no models: register them with `llmctl model scan --add` or
`llmctl model add`. `XDG_CONFIG_HOME` and `XDG_STATE_HOME` are respected.

**Slots.** A server answers one request at a time unless it has more slots:
`parallel = 2` in a model's `[models.<name>]` table, or
`llmctl start <model> --parallel 2`, which wins over the setting. The default is 1;
a value below 1, or more slots than the context has tokens, is refused. llama-server
divides the context between the slots, so with `ctx = 65536` and two slots each
request gets 32,768 tokens (recent builds round a share up to a multiple of 256).
With more than one slot, `start --dry-run` ends with a comment line giving the share
and `status` adds a `slots` line. Under `--json` the plan and `status` hold
`parallel` and `slot_ctx`, the share (in `status`, the one the server reports once
it is up), and for a server llmctl started `ctx` stays the whole context. For a
server llmctl did not start, `parallel` and `slot_ctx` are null and `ctx` is what
that server reports, which is one slot's share if it has several. A model with
`ctx = 0` leaves the context to the model, so no share is given: `slot_ctx` is null,
and with more than one slot `status` gives `ctx` as 0. `restart` keeps the slots
the server was started with; `bench run` starts its server with one slot whatever
the setting, as it sends one request at a time.

**Router mode.** With `mode = "router"` at the top of the config, `llmctl start`
with no model runs one llama-server as a router of every configured model, which
loads a model on the first request that names it (and keeps up to four loaded,
llama-server's default, unloading the one used least recently). At each start llmctl
writes the router's presets file, `presets.ini` in the state folder, from the config:
a section per model with its file, `ctx`, `parallel`, the headroom and its `args`, as
a single server of it gets them. `--ctx`, `--parallel` and `--headroom` apply to every
model, `--vision` loads each model's `mmproj`, and `start --dry-run` shows the file as
comments under the command. Each flag in `args` becomes one key with at most one
value, so a flag given twice in one spelling or a value holding `;` or `#` is
refused (`_` and `-` in a long flag count as one spelling, as llama-server reads
them), and the settings llmctl writes win over the same flags in `args`. Give each
flag once: of two spellings of one flag, such as `-ngl` and `--n-gpu-layers`, the
router keeps the one that sorts last, not the one given last. `llmctl start <model>`
still starts that model on a server of its own; without the setting, `start` needs a
model as before. `restart` writes the presets file again as it was at the start.

`status` of a router gives no `model`, `file` or `ctx`: a `models` line lists the
models it can serve and a `loaded` line those it has loaded, and its RAM and VRAM
count the servers it starts for them. Under `--json`, `models` holds each one's
`name` and `state` as the router gives it (`loaded`, `unloaded`, `loading`, ...), and
an `exit_code` once a load of it has failed; for a server of one model the field is
left out. Every request to a router names its model, so `harness run`, `ask` and
`env` take `--model` (`-m`), which a router needs; a server of one model takes no
other name than its own. `harness run` of a harness already open with another model
is refused: its session keeps the model it was opened with. A session llmctl kept no
record of (opened by hand or by an older llmctl) is attached to only without `--model`.
`bench run` and `bench tools` refuse a router, and `model remove` refuses a model it
serves.

`harness ask` reads a harness's output as stream-json events (what Qwen Code
prints) unless its `[harnesses.<name>]` table sets `output = "text"`, which takes
the whole output as the answer. Any other value is read as text.

`harness ask` warns when another job is still running on the same server, and
names it: jobs that share a slot (a server llmctl starts has one unless the model's
`parallel` setting or `start --parallel` gives it more) take turns, and each turn
re-evaluates the prompt the other's turn pushed out of the cache. The warning is in
the result's `warnings` under `--json`.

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
