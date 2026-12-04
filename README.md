# llmctl

**Hand a coding task to a local model from a script, and get a job back.**

`llmctl` runs a coding agent you already have (Qwen Code out of the box, or any
command you configure) against a local [llama.cpp](https://github.com/ggml-org/llama.cpp)
server, with no terminal involved. Each task is a job: it has an id, it can be
detached, followed, resumed and read back days later, and everything about it comes
out as JSON with a published schema.

```console
$ llmctl start qwen-q4
$ llmctl harness ask qwen "calc.py has a bug: add() should return the sum of a and b. Fix it."
job 18ab71 (qwen): done

Fixed. `calc.py` now has `add(a, b)` returning `a + b` (was `a - b`). I couldn't execute
it to test at runtime (no shell tool available in this session), but the change is a
single-line edit verified by re-reading the file.

5m 23s, 5 turns, 54,109 tokens in, 762 out
continue: llmctl harness ask qwen -r 18ab71 "..."
```

The same job, for a program:

```console
$ llmctl harness result 18ab71 --json | jq '{job, state, ok, turns, seconds, approval, denials}'
{
  "job": "18ab71",
  "state": "done",
  "ok": true,
  "turns": 5,
  "seconds": 323.4,
  "approval": "auto-edit",
  "denials": []
}
```

(The agent had no shell because the default approval mode lets it edit files but
not run commands. `--approval yolo` lifts that; `denials` lists what was refused.)

## Why

Plenty of tools load and swap local models: [Ollama](https://ollama.com),
[LM Studio](https://lmstudio.ai), [llama-swap](https://github.com/mostlygeek/llama-swap),
and llama-server's own router mode. llmctl's server commands are a thin, honest layer
over `llama-server` and are not the reason to use it. The reason is what sits on top:

- **Agent tasks as jobs.** `harness ask` runs one task headless. `-d` detaches it
  into tmux and returns a job id; `result --wait` blocks on it; `--stream` and
  `--follow` give its events as JSON lines; `-r <job>` continues the conversation
  where it ran. A job is a folder of plain files, so it can be read back long after
  the process is gone.
- **The agent you already use.** llmctl does not bring its own agent loop. A harness
  is a command line with `{url}`, `{model}` and `{key}` filled in, so the local model
  is driven by a real agent's tools, prompts and permission modes.
- **A contract a program can rely on.** Every command but `attach` takes `--json`. Failures carry a
  stable `code` that decides the exit code. `llmctl schema` prints the JSON Schema of
  every command's output, so a caller (a script, CI, or a bigger agent delegating
  cheap work) can learn the whole interface from one command. Each command is also a
  Python function returning a pydantic model.
- **Checks made for local models.** `bench tools` asks the model for one tool call
  and says exactly how it failed, before an agent spends an hour on a model that
  cannot make one. `ask` warns when two jobs share a server slot and will keep
  evicting each other's prompt cache. `status` says which other process holds your
  VRAM.

### Ideas worth taking

If you are building something similar, these are the parts that paid off, and none
of them needs llmctl:

1. **A job is a directory.** The command, the output as it is written, stderr and the
   exit code each go to a file. Foreground and detached runs write the same files, so
   one reader serves both, a finished job needs no daemon, and "follow from the first
   event" is reading a file.
2. **Publish the schema from the code.** The result types are pydantic models, so
   `schema` is generated, never written, and a test holds this README to it.
3. **Error codes decide exit codes.** One enum maps every failure to a name and one of
   five exit codes; a caller branches on `$?` or on `error.code`, never on a message.
4. **Test the tool call first.** One request with one tool tells you whether the
   chat template and the model can drive an agent at all.

## Install

```sh
git clone https://github.com/Mahoskian/llmctl && cd llmctl
uv tool install --editable .
```

Needs Linux, Python 3.12+, `tmux`, and a built `llama-server`. `nvidia-smi` is
optional (used for VRAM figures, over every NVIDIA card). For the harness commands,
install the agent itself, such as Qwen Code.

```sh
llmctl model scan --add           # register the GGUF files in LM Studio's folder
llmctl bench run qwen-q4          # speed, memory, and whether it can call tools
llmctl start qwen-q4
llmctl harness ask qwen "add a test for calc.py"
```

## Usage

**Tasks (headless)**

```sh
llmctl harness ask qwen "fix the bug in calc.py"   # one task; prints the answer
llmctl harness ask qwen -r <job> "now add a test"  # continue that conversation
llmctl harness ask qwen -d "long task"             # detached; returns a job id
llmctl harness result <job> --wait                 # its state and answer
llmctl harness ask qwen --stream "long task"       # the job, each event, the result: JSON lines
llmctl harness result <job> --follow               # the same for a task already started
llmctl harness cancel <job>                        # stop a detached task
llmctl harness jobs                                # recent tasks
llmctl harness jobs prune                          # remove finished tasks over 30 days old
llmctl harness jobs prune --days 7                 # ... or over 7; running ones always stay

llmctl harness ask qwen --approval plan "how would you split this module?"
llmctl harness ask qwen --worktree try-1 "refactor it"   # in a git worktree, not in place
```

A job is `running`, `done`, `failed`, or `lost` (it ended with no exit code: it was
killed, or the machine restarted). `ask` and `result` exit 1 on the last two.
`--approval` takes the harness's own modes (Qwen Code: `plan`, `default`,
`auto-edit`, `yolo`); the default is `auto-edit` where the harness has it.

**Harnesses (interactive)**

```sh
llmctl harness run qwen           # open Qwen Code in tmux, in this directory
llmctl harness list               # known harnesses, and which are open
llmctl harness stop qwen

llmctl harness run -m qwen-q4 qwen  # against a router: the model its requests are for
llmctl harness add mine my-agent --url {url} --model {model}
llmctl harness run -- <command>   # any other command, with the variables set
eval "$(llmctl harness env)"      # or just the variables: OPENAI_BASE_URL etc.
```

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

```console
$ llmctl status
state:   running
url:     http://127.0.0.1:8080
model:   inkling
file:    /home/you/models/Inkling-2-Mini-Q6_K.gguf
context: 131,072
uptime:  19m 16s
session: llmctl
log:     /home/you/.local/state/llmctl/server.log
ram:     24.9 GB
vram:    12.9 GB of 15.9 GB
```

The VRAM figures cover every NVIDIA card; `status` adds a line per card when there
is more than one, and names any other process holding VRAM.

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

```console
$ llmctl bench history
┏━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━┓
┃ when        ┃ model           ┃ context ┃ gen tok/s ┃ prompt tok/s ┃ vram    ┃ ram     ┃ gpu layers ┃ other vram ┃ tools ┃
┡━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━┩
│ 12-03 00:32 │ qwen-q4         │ 32,768  │ 13.5      │ 1094         │ 13.0 GB │ 6.4 GB  │ 51/66      │ -          │ pass  │
│ 12-03 21:40 │ bonsai-27b-q1-0 │ 65,536  │ 107.7     │ 2234         │ 8.0 GB  │ 2.2 GB  │ 65/65      │ -          │ pass  │
│ 12-03 21:56 │ inkling         │ 131,072 │ 27.2      │ 347          │ 13.4 GB │ 23.6 GB │ 49/49      │ -          │ pass  │
└─────────────┴─────────────────┴─────────┴───────────┴──────────────┴─────────┴─────────┴────────────┴────────────┴───────┘
```

`bench run` starts the model if nothing is running and stops it afterwards; it
measures a model llmctl already serves as it runs, and never interrupts a different
one. `bench tools` exits 1 when the check does not pass, and says why: the model
answered in text, the arguments were not valid JSON, a required argument is missing,
or it called a tool that does not exist.

`model`, `bench` and `harness` run bare print their help.

## Scripting

Every command but `attach` takes `--json` and prints its result as one JSON document
on stdout (`harness run` with `-d` only; `logs -f` hands over to `tail`). Each is
also a plain function that returns that result as a pydantic model:

```python
from llmctl.commands import harness, start, status

start.run("qwen", ctx=32768)  # StartResult
status.run().state  # "running"
harness.ask("qwen", "add a test for calc.py").answer  # AskResult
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

**GPU fields.** In `status --json`, `resources.gpu_used_mib` and
`resources.gpu_total_mib` are the totals over the cards, `resources.gpus` lists each
card (`index`, `name`, `used_mib`, `total_mib`), and `resources.vram_mib` is what the
server holds on all of them. Without `nvidia-smi`, or when it fails, these are null
and `gpus` is empty, as are `vram_mib` and `other_vram_mib` in `bench run --json`;
no command fails for it.

## Configuration

| What | Where |
| --- | --- |
| Server path, port, models, custom harnesses | `~/.config/llmctl/config.toml` (created on first run) |
| Log, running-server record, router presets, harness jobs | `~/.local/state/llmctl/` |

`llama-server` is looked up on `PATH` by default. To use a specific build, set
`server` in the config or export `LLMCTL_SERVER=/path/to/llama-server`. A fresh
config has no models: register them with `llmctl model scan --add` or
`llmctl model add`. `XDG_CONFIG_HOME` and `XDG_STATE_HOME` are respected.

### Harnesses

`qwen` and `aider` are built in. `qwen` has everything `ask` uses; `aider` is set up
for `harness run` only, so `harness ask aider` is refused as `unsupported` until you
give it an `ask` setting. `harness add` defines a harness for `run`; for `ask`, write
its table by hand. A table named after a built-in overrides it.

```toml
[harnesses.mine]
command = ["my-agent", "--base-url", "{url}", "--model", "{model}", "--api-key", "{key}"]
ask = ["--print"]     # added for a headless run; the prompt goes last
output = "text"       # the whole output is the answer
```

| Key | Used for |
| --- | --- |
| `command` | Opening it. `{url}`, `{model}` and `{key}` are filled in everywhere. |
| `ask` | Words added for a headless run. Without it the harness cannot be asked. |
| `new_session`, `resume` | Words that name a new conversation or continue one; `{session}` is its id. Needed for `-r`. |
| `worktree` | Words that make it work in a git worktree; `{worktree}` is the name. Needed for `--worktree`. |
| `approvals` | The values `--approval` may take; `{approval}` is the one chosen. |
| `output` | `"stream-json"` (the default: one JSON event per line, what Qwen Code prints) or `"text"`. Any other value is read as text. |

`harness ask` warns when another job is still running on the same server, and
names it: jobs that share a slot (a server llmctl starts has one unless the model's
`parallel` setting or `start --parallel` gives it more) take turns, and each turn
re-evaluates the prompt the other's turn pushed out of the cache. The warning is in
the result's `warnings` under `--json`.

### Slots

A server answers one request at a time unless it has more slots:
`parallel = 2` in a model's `[models.<name>]` table, or
`llmctl start <model> --parallel 2`, which wins over the setting. The default is 1;
a value below 1, or more slots than the context has tokens, is refused.

- llama-server divides the context between the slots, so with `ctx = 65536` and two
  slots each request gets 32,768 tokens (recent builds round a share up to a multiple
  of 256).
- With more than one slot, `start --dry-run` ends with a comment line giving the
  share and `status` adds a `slots` line.
- Under `--json` the plan and `status` hold `parallel` and `slot_ctx`, the share (in
  `status`, the one the server reports once it is up), and for a server llmctl
  started `ctx` stays the whole context.
- For a server llmctl did not start, `parallel` and `slot_ctx` are null and `ctx` is
  what that server reports, which is one slot's share if it has several.
- A model with `ctx = 0` leaves the context to the model, so no share is given:
  `slot_ctx` is null, and with more than one slot `status` gives `ctx` as 0.
- `restart` keeps the slots the server was started with; `bench run` starts its
  server with one slot whatever the setting, as it sends one request at a time.

### Router mode

With `mode = "router"` at the top of the config, `llmctl start` with no model runs
one llama-server as a router of every configured model, which loads a model on the
first request that names it (and keeps up to four loaded, llama-server's default,
unloading the one used least recently). `llmctl start <model>` still starts that
model on a server of its own; without the setting, `start` needs a model as before.

**The presets file.** At each start llmctl writes the router's presets file,
`presets.ini` in the state folder, from the config: a section per model with its
file, `ctx`, `parallel`, the headroom and its `args`, as a single server of it gets
them.

- `--ctx`, `--parallel` and `--headroom` apply to every model, `--vision` loads each
  model's `mmproj`, and `start --dry-run` shows the file as comments under the
  command.
- Each flag in `args` becomes one key with at most one value, so a flag given twice
  in one spelling or a value holding `;` or `#` is refused (`_` and `-` in a long
  flag count as one spelling, as llama-server reads them), and the settings llmctl
  writes win over the same flags in `args`.
- Give each flag once: of two spellings of one flag, such as `-ngl` and
  `--n-gpu-layers`, the router keeps the one that sorts last, not the one given last.
- `restart` writes the presets file again as it was at the start.

**Status.** `status` of a router gives no `model`, `file` or `ctx`: a `models` line
lists the models it can serve and a `loaded` line those it has loaded, and its RAM
and VRAM count the servers it starts for them. Under `--json`, `models` holds each
one's `name` and `state` as the router gives it (`loaded`, `unloaded`, `loading`,
...), and an `exit_code` once a load of it has failed; for a server of one model the
field is left out.

**Harnesses and a router.** Every request to a router names its model, so
`harness run`, `ask` and `env` take `--model` (`-m`), which a router needs; a server
of one model takes no other name than its own.

- `harness run` of a harness already open with another model is refused: its session
  keeps the model it was opened with.
- A session llmctl kept no record of (opened by hand or by an older llmctl) is
  attached to only without `--model`.
- `bench run` and `bench tools` refuse a router, and `model remove` refuses a model
  it serves.

## Limits

- Version 0.1.0, built for one Linux machine with NVIDIA cards. One server at a
  time; nothing here schedules or queues jobs for you.
- `harness cancel` stops a detached job only; a foreground one is stopped by ending
  its `ask` (Ctrl-C, or closing the reader of `--stream`).
- [`backlog.md`](backlog.md) lists every known gap, mostly edge cases in job control
  and output parsing.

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

[MIT](LICENSE). Take the ideas, the code, or both.
