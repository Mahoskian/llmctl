# Backlog

Findings logged while the machine-contract epic (#2) and the runtime epic (#4) ran.
Each was found by a review, judged outside the task at hand, and left unfixed. None
has an issue yet. Unless marked "new", the behaviour predates the epic it was found
in. Sections 1 to 6 come from #2, section 7 from #4. Section 8 comes from a session
in which an agent drove llmctl, not from a review.

## 1. Job control gaps

Fits the runtime epic (#4).

- `harness cancel` on a foreground job prints state `running`, exits 0 and stops
  nothing: `jobs.cancel` only kills a tmux session, and a foreground job has none.
  This also applies to a job named by the first line of `ask --stream`.
- A detached job read between its record being saved and its tmux session existing
  reads `lost` once; the next read says `running`. `prune` keeps it.
- SIGTERM sent to the llmctl process alone leaves a plain foreground harness
  running. (A streamed run is stopped; new.)
- A second Ctrl-C during the two-second grace period of a streamed run leaves a
  harness that ignores SIGTERM running. (new)
- A child the harness starts in its own session escapes the stop of a streamed run.
- A job whose shell was killed (no exit code), in a session kept up by
  `remain-on-exit` or another window, reads `lost`, and `prune` keeps it until the
  session goes.
- A session kept up by `remain-on-exit` stays in tmux after its job is pruned:
  `prune` never touches tmux.
- A job's tmux session renamed by hand reads as stopped and is pruned while it runs.
- A job's window or pane moved into another session reads `lost` while it runs. (new)
- `harness result`, `jobs` and `cancel` ask the current client's tmux server, so a
  running detached job reads `lost` from a client on another server.
- A plain-text harness read after its exit code is written but before all its text
  is copied reads `done` with the text so far (not saved as a summary).
- Two `harness ask` started at the same moment can miss each other's busy-server
  warning; a foreground ask shows its warning only when it finishes. (new)
- `--host localhost` and `--host 127.0.0.1` against a server llmctl did not start
  do not see each other's jobs: the URLs are compared as text. (new)
- A stream that fails before the job exists has no `{"job": ...}` line. (new)

## 2. Robust output parsing

- A running job whose stream-json output holds an assistant message that is not an
  object makes `result()` raise `AttributeError` (`core/jobs.py`, `_text`/`finish`),
  which breaks `harness result` and `harness jobs`.
- A raw U+2028 inside an event splits it in two (`splitlines` in `_events`), so the
  stream and the result can disagree.
- A deeply nested line raises an uncaught `RecursionError` from `json.loads`.
- A very large text answer is copied whole into `summary.json` and into every
  `harness jobs --json` listing (202 MB printed for a 200 MB answer). Cap the size,
  or leave answers out of listings. (new)
- A text answer whose lines end in a bare carriage return prints on one line in the
  human view; `--json` is right. (new)
- A prompt or folder name that is not UTF-8 crashes with a traceback in `jobs._save`.
- A harness with no session support still prints a "continue with `-r <job>`" hint,
  and that command fails (`ui/views.py`).
- The first line of `show_ask` prints the harness name without escaping rich markup.
- `harness jobs` raises `TypeError` when job start times with and without a time
  zone are mixed.
- Each `ask` reads every job folder for the busy-server check (0.24 s with 150 lost
  detached jobs); following a detached job runs `tmux list-panes` every 0.25 s. (new)

## 3. `--json` on awkward stdout and stderr

- With stdout closed, full or a broken pipe, a failing command under `--json` ends
  in a traceback or exit 120 where it exits 3 without `--json`.
- With a non-UTF-8 stdout (`LC_ALL=C`), any `--json` output holding a non-ASCII
  character ends in a `UnicodeEncodeError` traceback. Writing JSON ASCII-only would
  close it for results and errors alike.
- `--json` uses that hand the terminal over (`logs -f`, `harness run` without `-d`)
  print no document; `logs -f` silently ignores `--json`.
- `attach` has no `--json`.
- The one-line error on stderr wraps at 80 columns when stderr is not a terminal,
  and at the terminal width for a long path (`ui/console.fail`).
- The "bad config file" error can run over several lines, and `cli.main` labels any
  stray pydantic `ValidationError` as a bad config file, also when it did not come
  from the config.

## 4. Config and start-up hardening

- Two `llmctl start` at the same moment race between the session check and its
  creation, and the loser renames the winner's `server.log` (`controller.py`).
- Writes to the config are uncoded: a read-only `config.toml` makes `harness add`
  end in a `PermissionError` traceback.
- `harness add` with a non-UTF-8 argument writes a value that breaks `config.toml`.
- A non-string `output` value for a harness fails the whole config load with a
  multi-line pydantic error, as every other typed field does.
- tmux renames a session name containing a dot or a colon, so `exists()` never finds
  it and a second start misreports.
- A server whose `/health` answers a JSON list crashes `status` with
  `AttributeError`; `/props` very deeply nested or cut short ends in a traceback
  (`server._get`).
- With no server running, `harness run` and `ask` exit 4 even when the harness is
  unknown or its program is missing, because the server is checked first.
- `status` exits 1 when nothing runs.
- `job.json` stores the raw machine id, which machine-id(5) says to hash. `prune`
  inside a container sharing the host's machine id and state folder would prune a
  running host job. (new)
- The busy-server warning assumes nothing about slots for a server llmctl did not
  start; reading the slot count from the server would make it exact. (new)

## 5. Test hygiene

- `tests/test_features.py` sets `TMUX=/tmp/x,1,0`, so one test starts a real tmux
  server on the socket `/tmp/x` with a `sleep 60` session after every suite run.
- With `FORCE_COLOR=1` set, 29 tests fail: llmctl's own consoles in
  `ui/console.py`, created at import, colour the error line and the root help.
- `COLUMNS=30` makes `test_cli_jobs_prune` fail by wrapping.
- The `plain_typer_output` fixture patches `typer.rich_utils.FORCE_TERMINAL`, which
  typer does not document; a rename makes every test error.
- Two suites running at once on the default tmux server once left a test session
  and its stand-in server behind; not reproduced.
- The plain-run test cannot tell stdin left alone from stdin on `/dev/null`, because
  pytest's own stdin is `/dev/null`.
- The source-tree import test fails when the caller sets `PYTHONPATH` to the venv's
  site-packages; run it with `-I -S`.
- The README examples' outputs and the `llmctl schema` key list are not pinned by a
  test.
- `tests/test_json_errors.py::test_a_json_flag_meant_for_the_harness_is_not_llmctls`
  is not isolated from the machine: it reads the real config and asks the real
  port, so it expects exit 4 (no server) and gets exit 5 (command not found)
  whenever a server is running there. Found while #29 landed.

## 6. Small doc fixes

- The module docstring of `llmctl/cli.py` still says every command takes `--json`.
- The `StreamJob` docstring in `core/models.py` still says its job can be cancelled.

## 7. Found while the runtime epic (#4) ran

### Stop and status

- `stop` waits for the tmux session to disappear (`controller.py`), so with
  `remain-on-exit` or a split server window a server that exits gracefully on SIGINT
  is still reported `forced` after the full timeout.
- A forced stop returns right after `kill-session`, before the server process has
  exited, so the port can still answer for a moment and `status` can say `running`
  just after a stop.
- `TmuxSession.pid`, which `status` uses for the resource figures, takes the first
  pane listed in the server window; after a split it can read another pane's
  process. (`interrupt` picks the oldest pane since #25.)
- When a server's record cannot be read, `status` says stop and restart do not
  apply, but `llmctl stop` does stop it.
- `stop` signals the pane's process group by pid. It assumes llmctl and the tmux
  server share a PID namespace, and that a wrapper around the server (`script`,
  `podman exec`, `ssh -t`) passes SIGINT on; a pane joined into the server window by
  hand (`join-pane`) that is older than the server gets the signal instead.

### Config edits

- An edit is a read-modify-write with no lock and no atomic replace: two edits at
  once, or a crash mid-write, can lose the file.
- Any edit rewrites CRLF line endings as LF.
- llmctl does not check the flags in a model's `args` against llama-server's
  options: an unknown one fails at start, and under a router it stops every model.

### GPU figures

- A process whose `used_memory` nvidia-smi prints as `[N/A]` counts as 0 MiB instead
  of unknown.
- `gpu._query` splits nvidia-smi's CSV on every comma, so a process whose path holds
  a comma gets a wrong name and 0 MiB.
- Cards are numbered as nvidia-smi lists them, which can differ from llama-server's
  `CUDA0`/`CUDA1` order.

### Context and slots

- For a server llmctl did not start, `status` shows one slot's share as `ctx`, not
  the whole context: it reads `/props`, which reports per slot. Both `parallel` and
  `slot_ctx` stay null there, though `/props` reports `total_slots`.
- A bench against a server that is already running with several slots records the
  whole planned context as its `ctx`, though each request gets one slot's share.
- The planned per-slot context is the plain division; llama-server rounds each share
  up to a multiple of 256, so `status` can show a little more than `--dry-run`.
- A model whose `args` include `--kv-unified` gives every slot the whole context;
  the plan does not account for it.
- A negative `--ctx` is not refused. With several slots the plan shows no share,
  but `status` of the running server shows the one the server reports. (new)
- When `ctx` and `parallel` both come from the config, the refusal of more slots
  than tokens still hints at `--ctx`. (new)

### Harness

- A reattach by `harness run` reports the caller's working directory, not the one
  the session was opened in.
- `harness run --json` with a command word that is not UTF-8 fails when it prints
  the result, after the session is open.

### Accepted limits of the tomlkit edits (new)

Known when #26 merged, and named in its PR:

- When another table splits an array of tables (`[[presets]]`), any edit regroups
  it, and a comment above the second part moves with it. The data is unchanged.
- A comment directly above a sub-table of a removed entry (`[models.a.notes]`),
  when that sub-table is written after another table, stays behind and can read as
  the next table's comment.
- Comments directly above an inline-table entry or a dotted key stay when that
  entry is removed; removing an inline entry leaves a double space.
- `remove_table` shifts tomlkit's private key index (`Container._map`); a test
  covers it, but tomlkit has no upper version bound.

## 8. Found while an agent drove llmctl (2026-12-03)

Not from a review: Claude Code ran `harness ask` jobs (Qwen Code, against inkling
and bonsai-27b-q1-0) as their manager, and these are what got in its way.

- A job stopped by `harness cancel` reads `lost`, with the detail "it ended without
  reporting an exit code (killed, or the machine restarted)", the same as a crash.
  There is no `cancelled` state, so a manager cannot tell its own cancel from a
  failure.
- The foreground-cancel gap in section 1 was hit in practice: `cancel` on a job
  started without `-d` returned `running`, and the job ended only when the calling
  shell was killed.
- `harness result` cannot tell a healthy job from a stuck one. A job in one long
  model turn (13 minutes, over 20,000 tokens generated) showed "2 events so far"
  throughout, and so did nothing to distinguish it from a hung one; the server log
  and `/slots` had to be read by hand. Report progress for a running job: the time
  since its last event, and the tokens generated so far when the server is
  llmctl's.
- `ask --stream` and `result --follow` print nothing during such a turn: Qwen Code
  writes an event only when a whole model message is complete.
- `ask` has no cap on turns or on repeated failures. One job made at least 69
  near-identical `run_shell_command` calls, each refused with "Deferred tool is not
  registered in this session", and stayed `running` for nine minutes until it was
  cancelled. Add a turn or time limit, or stop a job after N identical refused tool
  calls.
- `--approval` has nothing between `auto-edit` (no shell) and `yolo` (everything).
  An agent that cannot run its own tests needs its manager to run them and relay
  the failures with `-r`; three such rounds did not converge on a 200-line task.
  A scoped approval (for example, named commands in the job's directory) is the
  larger design question here.

## Repo settings

- `main` has no branch protection. Requiring the `checks` workflow would stop a
  merge on a failed run (as happened once with #17), and on a run that never
  started (as happened with #33, merged while GitHub Actions was degraded; its run
  passed later).
