# llama.cpp process pool

Chinese translation: [zh/llamacpp_pool.md](zh/llamacpp_pool.md).

Status: **implemented, unit-tested and accepted on the target machine (2026-11-21).** Decisions were taken with the
operator in four rounds; §13 and §15 record the two audits and §14 the operator's corrections, with their reasons. §17
records what the implementation covers, §18 the acceptance run on this machine (build, downloads, measured process
counts, parity, latencies and the injected failures).

## 1. Goal

Serve the 0.8B Instant model on one machine with one GPU (Tesla T10, 15 GB) from a pool of `llama-server`
processes. Every process runs `--parallel 1`, because the Instant reading needs the whole prompt in one
micro-batch and one slot. Concurrency therefore comes from the number of processes, not from batching inside one
process — up to the card's limit: the acceptance run (§18) measured that four children on a 16K context prefill
about as fast in aggregate as one, because the GPU is the bottleneck. What the pool adds beyond that is isolation:
a dead or wedged child costs one call, never the request.

**The business process is the parent, and the only thing an operator starts.** It reads its `.env`, starts the
children itself with the arguments it derives from that configuration, and on exit (Ctrl-C or a fatal error) it
stops every child it started. There is no separate launcher command, no second terminal, and nothing reads `.env`
except the business process: a child receives plain argv and environment. This is a parent/child relationship,
not just a fan-out of one process over several.

```
   [the only process an operator starts]
   startlux-decide serve            reads .env, then spawns and supervises its children
   prompt rendering, token counting, per-question tasks, /pool/status
                                     |
              round robin over questions (lane()), never inside one question
              a failed call moves to another live child and pins there
        +------------+------------+------------+-- ... --+
        |            |            |                       |
   llama-server  llama-server  llama-server          llama-server
   :18081       :18082       :18083                 :1808N
   parallel 1   parallel 1   parallel 1             parallel 1
   + mmproj     + mmproj     + mmproj               + mmproj
   (child)      (child)      (child)               (child)
```

## 2. Fixed decisions

| # | decision | value |
|---|---|---|
| 1 | model | `StartLux-Decision-v1.1-0.8B-Instant` only |
| 2 | engine | llama.cpp only; vLLM and transformers are out of scope |
| 3 | quantisation | **one level per service run**; level is configuration, default `Q8_0`, alternative `Q4_K_M` |
| 4 | images | **required**; every process loads `mmproj` (205 MB) |
| 5 | llama.cpp build | CUDA build of tag `b11549` with `patches/llama.cpp` 0001–0003; Instant needs a non-causal context |
| 6 | pool size | grown at start, **one process at a time, measuring each child's own VRAM (by PID) after it becomes ready**, until the next one would not fit |
| 7 | code placement | a self-contained subpackage in this project; existing engine code is not modified |
| 8 | observability | one read-only status endpoint on the existing business server |
| 9 | configuration | `.env` (ignored) + `.env.example` (committed) |
| 10 | supervision | restart a crashed process with backoff, give up after 3 consecutive failures and mark it red |
| 11 | startup failure | first process fails → exit non-zero with the reason; a later one fails → stop growing, serve with what is up |
| 12 | queueing | no in-flight cap; every request has a timeout and a timeout returns an error |
| 13 | operations | foreground only, no systemd, no daemon mode (research stage); **one process started by the operator** |
| 14 | business process | one process, and it is the parent of every inference child |
| 15 | configuration owner | `.env` belongs to the business process and carries everything it needs, including the child start-up parameters; children never read it |
| 16 | lane failure | a call that fails moves to another live child and the question stays pinned to the new one; a request is not failed while any child is live |
| 17 | reuse | **decided: composition.** Every child is wrapped in an existing `LlamaCppBackend`; the new module owns only lane choice, timeouts, moving and growth. The llama.cpp protocol is never copied. |

## 3. Layout and boundaries

New subpackage, no code edits to `backends/llamacpp.py` (its docstring now records why `cache_prompt` stays false),
`launch.py`, `pipeline.py` or the golden test:

```
startlux_decide/llamacpp_pool/
    __init__.py       exports PoolConfig, LlamaCppPool
    config.py         .env parsing and validation                    (read_env_file reads; load_config is pure)
    plan.py           how many processes and on which ports         (pure, drives a start_one + free_mb callable)
    runner.py         spawning, readiness probing, restart, cleanup (owns the child processes)
    backend.py        Backend implementation over N processes       (lane(), round robin, timeouts)
    status.py         the dict behind /pool/status                  (pure)
```

**Relationship to `LlamaCppBackend`: composition, not inheritance and not a copy.** `backend.py` builds one
`LlamaCppBackend` per port and forwards `readout` / `generate` to the lane's instance. The protocol
details (logit bias +100, `post_sampling_probs`, `top_k`, image prompt objects) already live there and are covered by
tests; copying them into a second implementation would let the two drift apart silently. What the pool owns is the
part that is new: choosing a lane, timing out, and load distribution. `LlamaCppBackend` itself is not changed.

**What `pipeline.py` actually pins down (why the per-question lane works).** `Decider._run` calls
`self.backend.lane()` exactly once per question (`pipeline.py:320`), and every call of that question — the knock-out
group reads (`:324`), the first read-out (`:334`), the thought chunks (`:425`) and the read-out after the thought
(`:341`) — goes through that one `lane` object. So a pool whose `lane()` returns a per-question lane (round robin
over questions) keeps every call of one question on one child. `req.lane` (set only in `_share`, `pipeline.py:297`)
is never used here: `_share` returns early because the pool reports `caches_prefixes = False` and the folder is
bidirectional (`pipeline.py:285`), so `prefill` is never called and `lane()` is called per question, not per request.
The engine calls receive `**req.kw()` — `media=` when the request has images — so the lanes must be real
`LlamaCppBackend`s, which accept that argument (`llamacpp.py:162-163`).

**What the pool backend itself must expose.** The pool object sits where `Decider` and `/health` see it, so besides
`lane()` it must set:

* `tokenizer` — the same tokenizer object the lanes got (one encode path for prompt building and token counting);
* `context_length` — taken from the children's `/props` (`default_generation_settings.n_ctx`), after the readiness
  check confirmed it equals `LLAMACPP_CTX`; `Decider.__init__` falls back to `DEFAULT_CONTEXT` when it is left
  unset (`pipeline.py:173`), which would mis-size the thought budget;
* `reads_images = True` — `Decider.reads_images` and `_images` read the **pool's** attribute
  (`pipeline.py:182,268`), but `_media_prompt` checks the **lane's** (`llamacpp.py:245`) and needs the lane's
  `media_marker`; both come from `start()`, so every lane is `start()`ed (one `/props` per lane) before serving;
* `streams = False`, `caches_prefixes = False`, `prefill` = the base no-op — Instant does not think and no prefix
  cache exists, and nothing in the pipeline may be led to believe otherwise;
* `name = "llamacpp-pool"` — it shows in error text ("the llamacpp-pool engine of this server reads text only",
  `pipeline.py:269`) and in `/health`'s `engine` field;
* `describe()` — the pool keys (size, live, quant, ctx, mode `server`) plus the lane fields (`prompt_attention`,
  `bidir_mode`, `image_prompt`), since `/health` prints it verbatim (`server.py:233`).

**A lane is a movable pointer, not a fixed child.** `lane()` picks only among live children and returns a pool lane
object; the object forwards to whichever live child it currently points at. When a call fails there, the pool routes
around it. The exact rule:

* **What moves.** Only `BackendError`. `request_json` (`http.py:29-49`) turns a connection error, a timeout and any
  status other than 200/400/413/422 into `BackendError` after one try (the pool builds its children with `attempts=1`,
  §5) — so from the exception
  alone the pool *cannot* tell "child died" from "child timed out" from "child answered 500 while reloading"; they
  are all one class, and the pool does not try to classify them. A move is safe for all of them because every call
  of the Instant model is stateless and deterministic (`cache_prompt=false`, fixed prompt, no sampling for a
  read-out), so the answer does not depend on which child computes it. `BackendRequestError` (422; for example a
  prompt longer than `LLAMACPP_CTX`) is **never** moved — another child would refuse it identically, and retrying
  would hide the caller's own error.
* **Where to, and how often.** The call tries every live child that is not yet suspect, **at most once each**, in
  round-robin order starting after the failed one. There is no transport-level retry to hide behind: the pool builds
  every child with `attempts=1`, because a retry against the same child inside a fixed compute budget only burns that
  budget and manufactures a suspect, while the cross-child move already is the retry. A connection-level failure
  (reset, refused, exited) costs milliseconds per hop; a child whose attempt *times out* is marked suspect before the
  next hop, so the chain cannot revisit it and no hop costs more than its compute budget
  (`LLAMACPP_REQUEST_TIMEOUT_S`). The outer `LLAMACPP_SERVE_TIMEOUT_S` (`wait_for` around `decider.decide`, §4) bounds
  the whole walk, and it cuts the *request*, never a child: the worst case is `children x budget` (4 children x 10 s =
  40 s, inside the 60 s default), and a pool that grew past that simply gets its request cut mid-walk. When every live
  child has failed, or none is live, the call raises `BackendError` ("every live child failed" / "pool has no live
  processes", naming the last failure) → 502 (`server.py:198-200`), never a silent wait.
* **What a move does to the child.** A `BackendError` marks the child suspect and excludes it from `lane()` picks
  at once — that is the whole operational meaning of "the dead child leaves the live set at once". Whether it is
  dead or merely wedged is then the runner's business: `poll()` shows an exit → restart with backoff (§8); the
  process is alive → it stays suspect until a probe passes.
* **Re-admission.** A suspect child is probed in the background with a **tiny read-out** (a two-letter prompt, a
  short timeout), not with `/health`: with `--parallel 1`, a child whose one compute slot is wedged still answers
  `/health` 200. A passing probe returns it to the live set, and the probe keeps repeating while the child stays
  suspect — one failed probe does not spend the child, the next tick tries again. The interval is
  `LLAMACPP_PROBE_INTERVAL_S` (default 15 s, §5): the operator sets it to trade a wedged child's exclusion time
  against a tiny extra read-out per interval, and setting it to `0` disables the probe (a suspect child then comes
  back only through a restart). This is a verification item on the real build (§11).
* **Picking.** `lane()` also checks the handle's `alive()` (`poll()`) before returning it, so a child that exited
  between two requests is never handed out within the runner's ~1 s reaction window — a failed call would
  otherwise be the only detector.
* **Two clocks, one owner each.** `LLAMACPP_REQUEST_TIMEOUT_S` is a **compute** budget: it starts when the child
  actually starts computing (the call takes the child's lock and a GPU permit first, both outside the timing), and it
  is the only thing that judges a child. `LLAMACPP_SERVE_TIMEOUT_S` is the **request** budget in `server.py`: it
  answers 504 with `Retry-After` and never marks a child — waiting behind another call is a scheduling fact, not a
  sick process.
* **Concurrency.** The pointer move is one attribute write inside a single event loop. Two things bound the work in
  flight. One call per child: every attempt holds that child's `asyncio.Lock`, which matches its single
  `--parallel 1` slot, so a second call queues in Python instead of inside llama.cpp and the compute clock measures
  compute rather than queueing. And one pool-wide semaphore of `LLAMACPP_MAX_COMPUTE` (default 2) permits: one GPU
  time-slices every child on it, so letting four compute at once makes each about four times slower at the same total
  throughput — and a fixed 10 s budget would then kill healthy children. The invariants are: lock then permit, both
  acquired outside the timing; the permit released before the lock; neither held across a move.
  Knock-out group reads (`pipeline.py:324`) of one question share its lane, so they now run **one after another** on
  that child (`N x per call` instead of `max`); each failed read still moves independently, so one dying child can
  count several `lane_moves` for one question, and after the move the same question stays pinned to the new child.
* **Cancellation stops the child and is not a verdict.** `serve` runs with aiohttp's `handler_cancellation=True`, so
  a client disconnect cancels the request handler; the 504 budget cancels it too. `_gather` cancels the question
  tasks and each in-flight lane call, and its aiohttp request closes the TCP connection to llama-server. llama-server
  sees the closed socket (`req.is_connection_closed` -> `server_response_reader` destruction ->
  `SERVER_TASK_TYPE_CANCEL`) and cancels its task. The pool therefore releases the lane lock and the GPU permit
  immediately, keeps no cooldown, and does **not** mark the child suspect (no `lane_moves`). The accepted failure mode
  is a delayed upstream cancel: a new call queued behind the residue can spend its own compute budget and be marked
  suspect; the transport backstop is `request_timeout_s + TRANSPORT_GRACE`. Two concurrent calls on one `PoolLane` may
  write back a stale `_index` (the pointer is read before the lock); it is benign, because each attempt re-checks
  `suspect`/`alive()` before using the child.

This is safe only because Instant folders never generate: `cmd_serve` refuses a thinking mode on an Instant folder
(`cli.py:196`) and the pipeline refuses it per request (`pipeline.py:245-246`), so only `readout` runs. If this pool
is ever pointed at a thinking folder, a moved lane would change a thought's seed stream, and the pinning would have
to become strict again.

**Style constraints.** Every new module keeps `from __future__ import annotations` (Python 3.9) and a module
docstring written like the ones in `backends/*.py` — behaviour, boundaries, failure modes, environment variables —
per the repository's conventions.

## 4. Touch points in existing code

Four edits — three in code, all small and additive, plus documentation:

1. `cli.py`, `build_parser` (`serve`): add `--config` (default `.env`), add `llamacpp-pool` to the `--backend`
   choices, and give `--model`, `--backend`, `--host`, `--port` the default `None` ("unset"). `None` is the whole
   precedence mechanism — no `argparse.SUPPRESS` gymnastics: a value that is still `None` after parsing was not
   given, and is filled from the `.env` (real environment over file, §5), else from the built-in default (`vllm`,
   `127.0.0.1`, `8090`). The resolution lives in one helper called at the top of `cmd_serve`, **before the first
   use of any of the four** (`load_model_folder(a.model)`, `cli.py:195`) — not in `build_parser`, so the other
   subcommands (`launch-vllm`, `bench`, `eval`, `quantize` — each has its own parser) are untouched. Two traps to
   close: a `BACKEND` from `.env` never passes argparse's choices check, so the helper validates it against the
   same tuple — an unknown value must exit with a message, or `cmd_serve`'s dispatch `else` (`cli.py:233-234`)
   would silently build an MLX backend; and `SERVE_PORT` is a string in the file, parsed with the same `int` type
   argparse uses. `--model` stops being `required=True`; `cmd_serve` still refuses a non-pool backend without a
   folder, with the same wording as today. A malformed `.env` is a `ConfigError` naming the line number (§5) and
   `cmd_serve` turns it into `SystemExit` like its other configuration errors — never ignored; an explicitly given
   `--config` path that does not exist is also an error, while the default `.env` being absent is fine (env-only
   configuration).
2. `cli.py`, `cmd_serve`: one `elif` branch that uses the folder. For `llamacpp-pool` the folder (tokenizer and
   `decision_config.json`) comes from the resolved `--model`/`MODEL_DIR`. The branch builds the pool from the same
   config object the children are started from, then passes it as the backend; the existing `finally`
   (`cli.py:240-242`) stops it — the pool's `close()` is idempotent, so the app's `on_cleanup`
   (`server.py:253-254`) and the `finally` may both call it. A `SystemExit`, `KeyboardInterrupt` or config error
   inside pool start-up leaves nothing running: `pool.start()` stops everything it spawned before re-raising (the
   `VLLMServers.up()` pattern, `launch.py:325-333`).
   Starting with no arguments at all must work: `python -m startlux_decide serve` with a `.env` that names
   `BACKEND`, `MODEL_DIR` and the `LLAMACPP_*` keys starts the pool and the server.
   What must not change for the other backends: `launch-vllm` keeps its own `--model` `required=True` (`cli.py:119`)
   and gets **no** `--config` — it stays a plain vLLM helper, and a second reader of `.env` is exactly what
   decision #15 forbids; `_public_options` (`cli.py:246-267`) reads none of the four keys and needs no change; the
   vLLM error message ("the vllm backend needs --vllm-url …", `cli.py:223`) survives because resolution only fills
   `None`s. Two consequences to accept, not to engineer away: the `.env` is read on **every** `serve` run, so a
   stray `.env` in the working directory also supplies `SERVE_HOST`/`SERVE_PORT`/`BACKEND` to a vllm or
   transformers run — that is the precedence rule applied uniformly, and the docs note it when this lands; and the
   duties are split, so the generic helper resolves only `BACKEND`/`MODEL_DIR`/`SERVE_HOST`/`SERVE_PORT` while the
   pool's `load_config` (which requires the `LLAMACPP_*` keys) runs **only inside the pool branch** — a vllm run
   with an unrelated `.env` must not be asked for `LLAMACPP_BIN`.
3. `server.py`: `create_app` gains one optional parameter, a read-only `pool_status` callable; when given, a
   `GET /pool/status` route is added, and the decision handler wraps **the `decider.decide(...)` call**
   (`server.py:195`) — not the whole handler — in `asyncio.wait_for(..., timeout)`, catching `asyncio.TimeoutError`
   and answering 504 with a `Retry-After` header. `error()` does not set headers, so the response is built with
   `error(...)` and the header added before returning. Timeout on the body read stays aiohttp's job.
4. Documentation (no code): when this lands, the llama.cpp section of `engines.md`, `docs/api.md` (the
   `/pool/status` route) and the README's control table are updated in the same change — the repository's
   convention that docs follow behaviour.

Why the timeout sits around `decider.decide` only, and what cancellation does:

* `_envelope` (`server.py:92-122`) writes the access and request logs *after* the handler returns, so the timing and
  the 504 status line up either way. On the cancellation raised by a client disconnect it writes an access-log line
  with status 499 (the same fields as any other line) and, for a decision POST, a request-log line with status 499,
  `"response": null` and `"cancelled": true` (the parsed body is kept when there is one), then re-raises; no response
  or traceback is produced. `serve` starts the app with `handler_cancellation=True` (`cli.py`), so a client that
  closes its connection cancels the handler (the body read stays aiohttp's job).
* `_guard`'s `finally` (`server.py:186-207`) decrements `max_inflight` on the way out — cancellation included; the
  accounting is safe.
* On timeout, `wait_for` cancels the `decide` task; `_gather` (`pipeline.py:143-152`) cancels the question tasks,
  which cancels the in-flight lane calls (their aiohttp requests close the TCP connection to llama-server, which
  cancels its task). The request-log record is written with status 504 and no reply body (`request[_LOGGED]` was never
  set) — that is the correct, honest record.
* A cancellation unwinding through the pool releases the child lock and GPU permit immediately and does not judge the
  child (no suspect, no `lane_moves`); there is no cooldown residue (§3, §8). A client disconnect that races with the
  504 budget or a graceful-shutdown cancellation is logged as 499; that attribution is accepted.

## 5. Configuration (`.env`)

`.env` **is the business process's configuration file** — the one process an operator starts reads it and derives
everything from it, including the argv of the children it spawns. Children never read `.env`; they receive plain
argv and environment. The same keys are also accepted as real environment variables, which win over the file.
Nothing in the repository parses `.env` today (`os.environ` reads only), so `config.py` carries a small parser.

The business process's own settings live here too (`BACKEND`, `MODEL_DIR`, `SERVE_HOST`, `SERVE_PORT`), because a
deployment is "start this one process", not "type a long command plus a config file". The precedence rule is
stated once: **explicit command-line value > `.env` > built-in default**, and a key that has no meaningful default
is a required key, never a guessed value. Who validates what follows from that split: the CLI helper (§4) resolves
only the four business keys and validates `BACKEND` against argparse's choices tuple; `load_config` validates the
`LLAMACPP_*` keys and runs only when the resolved backend is `llamacpp-pool` — the same `.env` may carry settings
for a vllm run that has no business being asked for `LLAMACPP_BIN`. A `ConfigError` anywhere in this path is a
failed start (`SystemExit`, decision #11), never a silently ignored file.

Parsing rules (deliberately minimal, no new dependency):

* `KEY=VALUE` per line; blank lines and lines whose first non-blank character is `#` are skipped; an optional
  `export ` prefix is accepted and dropped.
* The value is stripped; a matching pair of surrounding single or double quotes is removed. No `$VAR` expansion, no
  inline comments (`KEY=value # note` keeps `# note` as part of the value — write comments on their own line), no
  multi-line values.
* A malformed line is a `ConfigError` naming the line number, never the value.
* `read_env_file(path) -> dict[str, str]` only reads; a missing file is fine (env-only configuration) and non-UTF-8
  is a `ConfigError`. `load_config(env: Mapping[str, str]) -> PoolConfig` never touches the disk.

| key | default | meaning |
|---|---|---|
| `BACKEND` | `vllm` | the backend the business process serves with; `llamacpp-pool` for this deployment |
| `MODEL_DIR` | **required for the pool** | the folder that holds the tokenizer and `decision_config.json` (not the GGUF); `--model` overrides it |
| `SERVE_HOST` | `127.0.0.1` | business server bind address; `--host` overrides it |
| `SERVE_PORT` | `8090` | business server port; `--port` overrides it |
| `LLAMACPP_BIN` | **required** | the patched CUDA build (`llama-server`); `.env.example` carries the path |
| `LLAMACPP_GGUF` | **required** | weights file; `.env.example` carries the path |
| `LLAMACPP_MMPROJ` | **required** | vision tower (mmproj-*-F16.gguf, ~205 MB); `.env.example` carries the path |
| `LLAMACPP_QUANT` | **required** | label only; validated against the GGUF file name (the file name must contain it) |
| `LLAMACPP_CTX` | `16384` | `--ctx-size`; a longer prompt is refused, never truncated |
| `LLAMACPP_BATCH` | equal to `LLAMACPP_CTX` | `-b` and `-ub`; the micro-batch must hold the longest prompt |
| `LLAMACPP_GPU` | unset | if set, exported as `CUDA_VISIBLE_DEVICES` for the children (the `launch.py` pattern) **and** the GPU whose free memory the growth rule reads (its first index); `--device` is not used (its value is a device name like `CUDA0`, not an index) |
| `LLAMACPP_BASE_PORT` | `18081` | first process' port; the next ones add 1, 2, … |
| `LLAMACPP_MAX_PROCS` | `0` | hard cap; `0` means "VRAM decides" |
| `LLAMACPP_VRAM_RESERVE_MB` | `1024` | memory kept free for the driver and anything else on the card |
| `LLAMACPP_READY_TIMEOUT_S` | `90` | a process that has not become ready by then is a failed start |
| `LLAMACPP_REQUEST_TIMEOUT_S` | `10` | one engine call's **compute** budget: the clock starts when the child starts computing (lock and GPU permit taken first), and this is the only timeout that judges a child (§3, §8). 10 s is about 37K prompt tokens at this card's ~3.7K tok/s — raise it if `LLAMACPP_CTX` goes far above 16K |
| `LLAMACPP_SERVE_TIMEOUT_S` | `60` | whole request, the `wait_for` budget; a request that runs over gets 504 with `Retry-After` and **no child is judged**. It must cover the slowest accepted request (7 questions x 11K tokens is ~20 s of GPU work) plus queue wait |
| `LLAMACPP_MAX_COMPUTE` | `2` | how many children may compute at once: one GPU time-slices them, so more only makes each slower at the same total throughput. `1` is fully serial; raise it only with more GPUs |
| `LLAMACPP_ATTEMPTS` | `1` | `LlamaCppBackend.attempts` for the standalone `llamacpp` backend; the pool always builds its children with 1, because a retry against the same child inside a fixed compute budget only burns that budget, and cross-child recovery is the lane's move (§3, §8) |
| `LLAMACPP_RESTART_LIMIT` | `3` | consecutive failures before a process is marked red and left down |
| `LLAMACPP_PROBE_INTERVAL_S` | `15` | seconds between background re-admission probes of a suspect child; `0` disables the probe (§3) |
| `LLAMACPP_BACKOFF_S` | `1,2,4` | delay before each restart attempt, parsed as a list of seconds |
| `LLAMACPP_LOG_DIR` | **required** | one log file per process; `.env.example` carries the path |
| `STARTLUX_LLAMACPP_BIDIR` | `server` | the bidirectional mode for the children **and** for the lanes (`LlamaCppBackend` reads `os.environ` itself, `llamacpp.py:106`); the pool sets it in both places, and refuses any explicitly configured value other than `server` (`off` allowed only as an explicit measurement override) |

Validation errors (`ConfigError`) always name the key. Path keys (`LLAMACPP_BIN`, `LLAMACPP_GGUF`, `LLAMACPP_MMPROJ`,
`LLAMACPP_LOG_DIR`) have **no code default**: a missing one is an error naming the key — never a guessed path, which
would silently point the run at another machine's layout. Numeric keys are range-checked (`LLAMACPP_CTX >= 1024`,
ports 1024–65535, timeouts > 0, `LLAMACPP_PROBE_INTERVAL_S >= 0`, `BACKOFF_S` a non-empty list of positive numbers).
Nothing writes to the process environment except the single `STARTLUX_LLAMACPP_BIDIR` assignment above, done before
the lanes are built.

The precedence rule has **no per-backend exception**: every `serve` run resolves `BACKEND`, `MODEL_DIR`, `SERVE_HOST`
and `SERVE_PORT` the same way — explicit command-line value, then `.env`, then built-in default — because there is
one reader and one order. The `LLAMACPP_*` keys are resolved by the same order inside `load_config`, with `.env`
values losing to real environment variables and the built-in defaults of the table applying last.

`.gitignore` gains `.env`; `.env.example` is committed with the same keys and the paths of this machine, one Chinese
comment block per key above it (the file is what an operator edits; keys, values and paths stay verbatim, and every
comment sits on its own line because the parser does not strip an inline `#`).

## 6. Fixed server flags

Every process is started with exactly these (the reasons are in [engines.md](engines.md) and
[deployment.md](deployment.md)):

```
--model $LLAMACPP_GGUF --mmproj $LLAMACPP_MMPROJ
--parallel 1 --ctx-checkpoints 0
--ctx-size $LLAMACPP_CTX -b $LLAMACPP_BATCH -ub $LLAMACPP_BATCH
--image-min-tokens 64 --image-max-tokens 1024
--host 127.0.0.1 --port <port>
-ngl 999 --no-webui --no-slots
```

`CUDA_VISIBLE_DEVICES` (from `LLAMACPP_GPU`) is set in the child environment. `STARTLUX_LLAMACPP_BIDIR=server` is
set in the child environment (see §5). GPU sampling stays off (default, `deployment.md` line 29) and
`cache_prompt=false` is already what the backend sends.

**Verification status of the flags.** `--parallel 1`, `--ctx-checkpoints 0`, `-b/-ub` and the image flags are the
measured settings of `engines.md`/`deployment.md` and are load-bearing (images and the bidirectional reading fail or
degrade without them); `--override-kv qwen35.attention.causal=bool:false` is the documented fallback and is used
only if the downloaded GGUF turns out not to carry `qwen35.attention.causal = false` — the downloaded Q8_0 file does
carry it (`gguf_dump`: `qwen35.attention.causal = False`, `qwen35.full_attention_interval = 4`,
`recurrent_layers = [True, True, True, False, …]`), so the fallback is not needed. `--no-webui`, `--no-slots` and
`-ngl 999` appeared in **no** project doc, so they were *assumed*; they are now checked in the b11549 source that this
deployment builds (`common/arg.cpp`: `--no-ui/--no-webui` at 3490, `--no-slots` at 3627, `-ngl/--gpu-layers` at 2802,
`--ctx-checkpoints` at 1701, `--image-min-tokens`/`--image-max-tokens` at 2641/2648), and the patched server's `/props`
exposes exactly the gate fields below (`tools/server/server-context.cpp`: `modalities.vision`, `media_marker`,
`mtmd_prompt_whole_when_non_causal`). An unknown flag makes llama-server exit immediately, so the first start still
proves the build, not just the source.

**Readiness (how a slow load is told apart from a dead or broken child).** `/health` 200 means the model is loaded
(it answers 503 "loading model" before), but says nothing about the multimodal projector or the non-causal context.
So readiness is:

1. `GET /health` polled every 1 s until 200 or `LLAMACPP_READY_TIMEOUT_S`; if the child's `poll()` shows it exited
   before that, it is a failed start **immediately**, with the exit code and the last ~20 log lines — the timeout
   is not waited out (the `VLLMServers.wait_ready` pattern, `launch.py:273-289`);
2. then `GET /props` once, and the child is ready only if it reports `modalities.vision = true` (images are
   required), `default_generation_settings.n_ctx == LLAMACPP_CTX`, a `media_marker`, and
   `mtmd_prompt_whole_when_non_causal = true`. The last one is **required, not warned about**: with images required
   and an Instant model, a child without patch 0003 would serve image prompts in three micro-batches — the
   `LlamaCppBackend` only emits a `RuntimeWarning` for that (`llamacpp.py:137-141`), and the pool refuses the child
   instead, so a build missing patch 0003 fails loudly at startup instead of silently costing accuracy.

A port that already answers before the pool starts anything is a leftover `llama-server` from an earlier run,
possibly with a different model or context — connecting to it would silently serve wrong answers. Such a port is
never used: the first process aborts with the port number in the message; a later process stops growth with
`growth_stopped: "port busy"`. The operator kills the leftover; the pool does not.

**Start with `no_proxy` when the shell exports a proxy.** Readiness (`/health`, `/props`) and the probe read-out are
plain `urllib` calls to `127.0.0.1`, and `urllib` sends every request — loopback included — to whatever `http_proxy`
the shell exports. With a proxy set and no `no_proxy`, the proxy answers the loopback call with 502 and a child that is
already listening is reported as `no /health answer within N s`, so the pool refuses to start. The children and the
lane traffic (aiohttp) are unaffected; only the stdlib probes are. This is a proxy-configuration matter, not a pool
setting — the fix belongs in the shell:

```bash
no_proxy=127.0.0.1,localhost,::1 python -m startlux_decide serve
```

(`no_proxy` in the shell profile works equally well. Do not "fix" it by exporting a proxy for the service.)

## 7. Growing the pool

`plan.py` is pure in the sense that it does no I/O itself: it drives a `start_one` callable and a `free_mb` callable
(the runner owns the children). The children are identical (same flags, same GGUF), so one child's measured cost is
every child's cost:

```
start process 1                       # any failure here is fatal: config, path, build or port is wrong
wait until it is ready (§6)
costs = []
while max_procs == 0 or len(procs) < max_procs:
    free = free_mb()
    if costs and free - reserve_mb < 1.2 * max(costs):
        break                                  # the next process would not fit
    start process len(procs)+1 on base_port + len(procs)
    if it fails to become ready:
        stop growing; record its exit code, its log tail and the reason (see below)
    costs.append(vram_of(new child's pid))     # its own VRAM, measured once, after readiness
```

* `free_mb()` — the free memory of the GPU `LLAMACPP_GPU` names (its first index), or of the first visible GPU when it
  is unset, as `nvidia-smi --query-gpu=index,memory.free` reports it (total minus every compute app): this is what
  decides "fits or not", so anything else on the card (driver, other jobs) is accounted for automatically. A
  configured index that `nvidia-smi` does not list is an error, not a fallback to GPU 0.
* `vram_of(pid)` — `nvidia-smi --query-compute-apps=pid,used_memory`: the **child's own** allocation. This replaces
  the draft's "last measured delta of global free", which mixed the child's cost with the fluctuation of unrelated
  processes on the card (and with the driver's own drift). Per-PID is the same number without the noise; the
  global-delta stays only as the fallback when the driver does not report PIDs. Children are identical, so
  `max(costs)` ≈ the single measured cost; `max` plus the 1.2 headroom absorbs allocator and KV-buffer jitter
  between otherwise equal children. No `estimate_from(...)` of the first child's cost is needed: the loop measures
  the first child's own VRAM right after it becomes ready, so the second decision already uses a real number.
* A failed start after the first stops growth, but it is **not automatically "VRAM ran out"**: the recorded reason
  distinguishes an OOM-shaped log tail (CUDA out of memory / failed to allocate) from anything else (a crash, a bad
  flag, a busy port). The reason goes into `growth_stopped` in `/pool/status`; only the OOM case is labelled
  `vram`. That keeps "until VRAM is exhausted" while not disguising a build or configuration defect as a full card.

**Measured on the target machine** (§18): 16K context fits **4** children for both Q8_0 (2,944 MiB each) and Q4_K_M
(2,676 MiB); 8K context fits 6 (Q8_0, 1,952 MiB) and 8 (Q4_K_M, 1,684 MiB). The pre-run estimate of 9–10 / 12–13 was
wrong because the 16K compute buffer, not the weights, dominates each child. The numbers are documented from the
acceptance run and are not asserted in code.

## 8. Failure policy

| event | behaviour | visible as |
|---|---|---|
| first process fails to start | `SystemExit`, children stopped, reason includes the last 20 log lines | process exit code 1 |
| later process fails to start | stop growing, keep the rest; reason recorded (OOM vs other, §7) | `started: n` below what growth would allow, `growth_stopped: reason` |
| target port already in use | never connect to the pre-existing listener; first process: abort, later: stop growth | `growth_stopped: "port busy"` or exit 1 |
| process crashes while serving | restart with 1/2/4 s backoff; restarts are serialized per lane, never two starts at once | `restarts` counter, `state: "restarting"` |
| 3 consecutive failures | leave it down, do not retry | `state: "failed"` in `/pool/status` |
| engine call exceeds its compute budget (`LLAMACPP_REQUEST_TIMEOUT_S`) | the child is marked suspect and the call moves to the next live child (§3); it fails with 502 only when every live child was tried or none is left. The budget starts when the child computes, so queueing never triggers it | log line with the URL and the elapsed time; rising `lane_moves` |
| child exits during a request | the call fails once; the lane marks that child suspect, moves the question to another live child and retries there, so the request is not failed while a child is live. The answer does not change: the calls are stateless and deterministic. The suspect child leaves the picks at once (and `alive()` skips it, §3), so new questions never reach it while it restarts | `lane_moves` counter in `/pool/status`, one log line naming both ports |
| restart racing with an in-flight call | no 502 while another child is live: the lane moves and **stays** on the new child for the rest of that question (the pinning follows the move) | `restarts` on the dead child, `lane_moves` on the pool |
| child wedged (listening, not answering) | invisible until a call times out on it (up to `LLAMACPP_REQUEST_TIMEOUT_S` of one caller's latency); then suspect + background probe (§3); back into the live set when a probe read-out passes | timeouts and `lane_moves` on its port |
| restarted child | re-enters the live set only after the same readiness gate as at start-up (`/health` + `/props`, §6) | state back to `live` in `/pool/status` |
| no live child, or every live child failed the call | `BackendError` → 502 ("every live child failed" / "pool has no live processes"); no request is answered by a dead or half-loaded child and none waits silently | 502 |
| whole request exceeds `LLAMACPP_SERVE_TIMEOUT_S` | 504 with `Retry-After`; **no child is judged** — the request ran out of wall clock, which says nothing about a child. Cancellation closes the upstream connection so llama-server stops the task; the pool releases its lock and GPU permit at once (§3) | access log line |
| a call is cancelled by the 504 or by the client | the lane lock and GPU permit are released immediately; not suspect, no `lane_moves`, no cooldown; a client disconnect is logged as 499 (access log and request log with `"cancelled": true`) | 504 request log line, or 499 access/request lines for a client disconnect; no suspect and no `lane_moves` |
| prompt longer than `LLAMACPP_CTX` | llama-server refuses; the request gets 422 with its reason | `BackendRequestError` path |
| Ctrl-C during growth or serving | `pool.start()`'s own cleanup on any exception plus `cmd_serve`'s `finally`: SIGINT to every child, wait 5 s, SIGKILL the rest | nothing left on the GPU |

How the runner notices a crash at all: one supervision task in the runner ticks about once a second and calls
`poll()` on every child (the `VLLMServers.wait_ready` pattern, `launch.py:273-289`); an exited child is marked
excluded and restarted with backoff, restarts serialized per lane. There is no per-child thread and no other
poller; request failures and `alive()` at pick time (§3) cover the rest.

No fallback that hides a failure: a pool with 0 live processes refuses requests with 502 ("the pool has no live
processes") rather than pretending, and `lane()` never returns a dead or restarting child.

## 9. Observability

`GET /pool/status` (read-only). Unlike `/health`, it is **not** public: `/health` hides engine details from callers
without a key (`server.py:227-229`), and ports, PIDs and VRAM are exactly that kind of detail — so when API keys
are configured, `/pool/status` requires one; without keys configured it is open like `/health`.

```json
{
  "quant": "Q8_0", "ctx": 16384, "size": 10, "live": 9, "max_compute": 2,
  "growth_stopped": "vram", "vram_free_mb": 812, "lane_moves": 2,
  "processes": [
    {"port": 18081, "pid": 4242, "state": "live", "suspect": false, "restarts": 0, "uptime_s": 512},
    {"port": 18087, "pid": 4301, "state": "failed", "suspect": false, "restarts": 3, "uptime_s": 0},
    {"port": 18088, "pid": 4302, "state": "live", "suspect": true, "restarts": 0, "uptime_s": 64}
  ]
}
```

`state` is one of `live`, `restarting`, `failed`. `suspect` is a separate fact, not a fourth state: the process is
alive but a call failed on it and its probe has not passed yet, so `lane()` routes around it and it is not counted in
`live` (which counts **usable** children, §9's "how many are usable now"; §11 step 7 depends on this being visible).
Keeping the two apart means a suspect child that then exits still becomes `restarting`/`failed` without losing the
reason it was excluded. `lane_moves` counts moved **calls**, not questions: a knock-out
group that hits a dying child can move several calls of one question (§3). It is the number an operator watches to
tell "one flaky child" from "the machine is falling over" — and timeouts plus `lane_moves` on one port are what a
wedged child looks like.

There is no `planned` size: growth is adaptive, so the fields are the started size and the reason growth stopped.
`vram_free_mb` is one `nvidia-smi` call per request of the endpoint; the per-child numbers are not re-measured here
(they were measured once at growth, §7). `max_compute` is the configured cap on children computing at once (§3): it
explains why a request can wait even when `live` is larger than the number of questions in flight.

`/health` keeps its current shape; the pool adds nothing there.

## 10. Test plan (TDD)

Seams, in the order they will be built. Each is a public boundary of the new subpackage; every item is one
red → green slice, and no test reaches inside a module.

| seam | signature | what it pins down | what it cannot see |
|---|---|---|---|
| S1 config | `read_env_file(path) -> dict`; `load_config(env: Mapping[str, str]) -> PoolConfig` | defaults, overrides (real env wins), quoting rules, missing required path → `ConfigError` with the key name, `BACKOFF_S` parsing | whether the paths exist on disk |
| S2 plan | `grow(config, free_mb: Callable[[], int], start_one: Callable[[], LaneHandle]) -> GrowthResult` | port sequence, stop rule (reserve, 1.2 × max cost, cap), first-failure fatal vs later-failure stop, `growth_stopped` reason recorded | real VRAM behaviour |
| S3 backend | `LlamaCppPool(readout/generate)`, `.lane()`; constructor takes `transport_factory: Callable[[str], Transport]`; per-child handles expose `alive()` | round robin per question, all calls of one question on one URL, a failed call moves through the bounded chain (every live non-suspect child at most once) and the question stays pinned, `BackendRequestError` never moves, a handle with `alive() == False` is never picked, an exhausted chain raises `BackendError` | the engine's protocol details (delegated to `LlamaCppBackend`), the runner's probe loop |
| S4 runner | `Pool.start()` / `.stop()` / `.status()` | spawns N fake servers, readiness (health + `/props` gate: a fake that answers `/health` but lacks the vision/patch-0003 fields is a failed start), restart with backoff, give-up after 3, SIGINT cleanup, pre-existing listener refused, a wedged fake (accepts the connection, never answers) is excluded after one timed-out call and re-admitted when its probe read-out passes | flag correctness of a real build (acceptance run) |
| S5 status | `pool_status(pool) -> dict` | semantics, not just shape: killing a child flips `live` and its entry to `restarting`/`failed`; a `growth_stopped` reason surfaces | the real GPU numbers |
| S6 server | `POST /v1/systemone` against `create_app(..., pool_status=...)` with a hanging backend | `asyncio.TimeoutError` → 504 with `Retry-After` (not a 500 from `_envelope`), `max_inflight` back to 0, access/request log lines still written, `/pool/status` reachable and key-gated | a real child's behaviour |

Why the seams are shaped like that:

* S2's `start_one` is what makes "first-failure fatal vs later-failure stop" testable — a plan function that only
  takes `config` and `free_mb` cannot express a failing start, and the draft's S2 signature could not pin that
  behaviour; it would have been implementation-coupled.
* S3 needs the `transport_factory` because `LlamaCppBackend` already accepts a `transport` (`llamacpp.py:104-115`);
  without a way to inject one per lane, the round-robin test would need real HTTP servers. Test transports record
  the URL of every call, which is what "all calls of one question on one child" means without a process.
* S5's danger was being tautological (code asserting its own JSON shape); it is pinned to the state transitions
  instead.
* S6 did not exist in the draft and is where a real bug would slip through: a `TimeoutError` escaping as a 500 from
  `_envelope` (`server.py:84-87`), or inflight leaking. It follows the existing `tests/test_server.py` pattern
  (`TestClient`/`TestServer`, a fake backend that raises or hangs).

* S3's move chain needs its bound pinned by the test itself: "try another child" without "at most once per child"
  loops or waits unboundedly on a systemic failure, and the all-children-fail 502 was untestable without asserting
  that each live child saw exactly one attempt.
* S4's wedged fake is what the exclusion/probe rule (§3) is pinned against — `/health` alone cannot see a wedged
  `--parallel 1` slot, so the fake must accept connections and never answer.

Fake servers for S4 are tiny Python scripts (echo a `/health`, serve a `/props` JSON, sleep, exit when asked),
comparable to `tests/fake_vllm.py` but much smaller; no model, no GPU, no network beyond localhost.

Vertical slices, each its own cycle:

1. S1 defaults and validation (quoting, `BACKOFF_S`, `BACKEND`/`MODEL_DIR`/`SERVE_*`, and the
   command-line > `.env` > default precedence).
2. S2 a single process and the port sequence.
3. S2 stop rule: free VRAM stays high → keeps growing; drops below reserve → stops; cap respected.
4. S2 first-failure is fatal; later failure stops growth and records the reason.
5. S3 one address, a read-out passes through and `lane()` stays stable across calls.
6. S3 two addresses, `lane()` pins one question to one URL.
7. S3 a dead address: the call moves to the live child, `lane_moves` becomes 1, and the question's next call goes
   to the new URL without another failed attempt.
8. S3 a `BackendRequestError` is never moved to another child; a call that fails on **every** live child raises
   `BackendError`, with each live child having seen exactly one attempt; no live lane raises `BackendError`.
9. S3 a handle whose `alive()` is `False` is never picked by `lane()` — a child that exited between two requests
   costs no failed call.
10. S4 starts two fake servers and reports `live: 2`.
11. S4 a fake that answers `/health` but not the `/props` gate → failed start with the reason.
12. S4 kills one child: it leaves `live` immediately, `restarts: 1` appears, and a question in flight moves.
13. S4 a wedged fake (accepts the connection, never answers): the call times out, the child is excluded from picks,
    and a passing probe read-out re-admits it.
14. S4 three failures → `state: "failed"`, no fourth attempt.
15. S5 status semantics after the kill above (including `lane_moves`).
16. S6 server: hanging backend → 504 + `Retry-After`, inflight 0; `/pool/status` gated.
17. `cmd_serve` branch: a no-argument start with a `.env` naming `BACKEND` and `MODEL_DIR`, and an explicit
    `--port` beating `SERVE_PORT` from the same `.env`, the pool class patched at the `cli` module boundary (an
    integration slice; the acceptance run covers it end to end).

The existing suite must stay green (`python3 -m unittest -v`), and the new tests are added to it
(`tests/test_llamacpp_pool.py`), stdlib only for S1, S2, S4 and S5 (the runner probes with `urllib`, as
`launch.py` does); S3 and S6 need `aiohttp` (lane sessions, `TestClient`).

## 11. Acceptance run (manual, on this machine)

**Run on 2026-11-21; results in §18.** The steps as written:

1. Build: `git clone --depth 1 -b b11549`, apply the three patches, `cmake -DGGML_CUDA=ON`, build `llama-server`;
   record which of `--no-webui` / `--no-slots` / `-ngl` the build accepts (§6).
2. Download the two GGUFs and the mmproj from the ModelScope `-GGUF` repository into `/mnt/largefiles`; verify the
   GGUF carries `qwen35.attention.causal = false` (the readiness `/props` gate will refuse the child otherwise, and
   `--override-kv qwen35.attention.causal=bool:false` is the documented remedy, not the default).
3. `python -m startlux_decide serve` **with no arguments** (the `.env` names `BACKEND`, `MODEL_DIR` and the
   `LLAMACPP_*` keys), in the foreground; `/pool/status` reports the pool and Ctrl-C leaves no child on the GPU.
   In a shell that exports a proxy, prefix `no_proxy=127.0.0.1,localhost,::1` (§6): the readiness probes are
   `urllib` calls to loopback and `urllib` would send them to the proxy.
4. One text question: the answer matches the single-process `--backend llamacpp` result on the same prompt.
5. One image question: same top option as the single-process run; the startup log shows no
   "separate micro-batches" warning and `/pool/status` shows every child passed the `/props` gate.
6. `kill -9` one child while a request is in flight: the request still succeeds on another child, `lane_moves`
   rises by one, and `/pool/status` shows the killed child leaving `live` immediately and coming back with
   `restarts: 1`.
7. `kill -STOP` one child (a wedge: listening, not answering) while a request is in flight: the request still
   succeeds, `lane_moves` rises, and `/pool/status` shows the child excluded from the live set; `kill -CONT` then
   brings it back through the probe (state `live` again). Verification item on the real build: that the probe
   read-out actually detects a wedged slot, and how long the exclusion of a merely slow child lasts in practice.
8. Cancel a long request (client disconnect) and immediately send a short request routed to the same child: it
   answers promptly because closing the upstream connection makes llama-server cancel the slot and the pool releases
   its lock and GPU permit at once (§3).
9. Restart with `LLAMACPP_QUANT=Q4_K_M`: more processes than Q8_0.
10. Note the measured per-child VRAM (by PID), process counts, first-token latency and peak VRAM in this page.

## 12. Open risks

* **CUDA 12.9 against tag b11549**: **resolved.** It builds with CUDA 12.9.86 once
  `-DCMAKE_CUDA_ARCHITECTURES=75` is set (the default ten-architecture list is ~4× slower for nothing) and
  `-DLLAMA_USE_PREBUILT_UI=OFF` stops the build from trying to fetch the web UI from a Hugging Face bucket (§18).
* **`-ub` equal to `LLAMACPP_BATCH`** costs a large compute buffer per process at 16K; **resolved by measurement**
  (§18): 16K fits 4 children, 8K fits 6 (Q8_0) or 8 (Q4_K_M). 16K remains the default; dropping to 8K is the
  documented trade for a bigger pool.
* **T10 has no bf16**: the build must not enable BF16 acceleration; fp16 is fine.
* **Patch 0003 is load-bearing** (see §6 readiness): with images required, a build whose `/props` lacks
  `mtmd_prompt_whole_when_non_causal` cannot serve at all under this plan. If the operator wants the degraded
  split-mode available anyway (warn instead of refuse), that is a decision to make before implementation.
* **Composition, decided** (§3): every lane wraps `LlamaCppBackend`, so the llama.cpp protocol has exactly one
  implementation. The consequence is accepted: this pool inherits that engine's behaviour and cannot diverge from it
  silently — which is the point.
* **A delayed upstream cancel can hurt the next call**: the pool now trusts llama-server to cancel a task when the
  connection closes and releases its lock and GPU permit immediately (§3). If a build delays that cancel, a call
  queued behind the residue can exhaust its own compute budget and be marked suspect; the transport backstop is one
  budget plus `TRANSPORT_GRACE`.
* **A wedged child is invisible until a call hits it**: `/health` stays 200 while the one `--parallel 1` slot
  hangs, so up to one `LLAMACPP_REQUEST_TIMEOUT_S` of one caller's latency is spent finding out (§3, §8). Accepted
  at research stage; the visible symptom is timeouts and `lane_moves` on that port.
* **Knock-out group reads serialize on the question's lane**: the per-child lock makes them run one after another
  (`N x per call` instead of `max`), so a wide question's first pass costs N budgets; `LLAMACPP_SERVE_TIMEOUT_S`
  bounds the request. Spreading a question's groups over several children would break the pinning the pipeline relies
  on, so this is accepted rather than fixed.
* **The 10 s compute budget is tied to the prompt sizes this card sees**: ~3.7K tok/s x 10 s is ~37K tokens, about
  2.3x the 16K context, so it is safe today — but a run with `LLAMACPP_CTX` far above 16K will time out every call and
  start killing healthy children. The key is the knob; there is no derived default.
* **A move chain can outlive the request budget**: `children x budget` (4 x 10 s = 40 s) fits the 60 s default, but a
  pool grown past ~6 children can be cut mid-walk by the 504. That is the intended shape — the request clock never
  judges a child — and it is why the two clocks are separate.
* **The probe bypasses the lock and the permit**: the runner's re-admission read-out talks to the child directly, so it
  can queue behind a moved call and lose its 5 s ceiling. The consequence is mild: the child stays suspect for another
  probe interval instead of being re-admitted.

## 13. Audit revisions

First audit. A record of that round — where a later revision (§14, §15) changed an item's behaviour, the item is
kept as history and the later section is the current policy.

1. §3 — Added the `pipeline.py` line-level proof that `lane()` is called once per question and that every call of
   that question (knock-out reads, first read-out, thought chunks, after-thought read-out) goes through that one
   lane (`:320`, `:324`, `:334`, `:341`, `:425`), and that `req.lane`/`_share` is inert because the pool reports
   `caches_prefixes = False` on a bidirectional folder (`:285`). The composition claim now rests on cited lines,
   not on an assertion.
2. §3 — Added the pool-level attributes the pipeline and `/health` read: `tokenizer` (same object as the lanes),
   `context_length` from the children's `/props` (`pipeline.py:173` — unset would fall back to `DEFAULT_CONTEXT`
   and mis-size the thought budget), `reads_images = True` (read on the pool at `pipeline.py:182,268` but on each
   lane at `llamacpp.py:245`, so both must be set and lanes must be `start()`ed), `streams`/`caches_prefixes`
   False, `name`, and the `describe()` shape.
3. §3 — `lane()` picks only live lanes; no live lane → `BackendError` → 502. A round robin that returns a dead or
   restarting child would turn one crashed process into failures on otherwise healthy questions.
4. §3/§10 — `prefill` dropped from the pool surface: the base method is a no-op (`base.py:99-100`) and is never
   reached (`pipeline.py:285`); listing it invited an implementation nobody calls.
5. §3 — Style constraints added: `from __future__ import annotations` (Python 3.9) and module docstrings written
   like `backends/*.py` — repository hard constraints the draft did not mention.
6. §4 — `pool.start()` must stop everything it spawned on any exception before re-raising (the `VLLMServers.up()`
   pattern, `launch.py:325-333`); closes the SIGINT-during-growth hole the draft left unowned.
7. §4 — The request timeout is specified precisely: `asyncio.wait_for` around the `decider.decide(...)` call
   (`server.py:195`), not the whole handler; `asyncio.TimeoutError` is caught and converted to 504 with
   `Retry-After` (an unconverted one becomes a 500 from `_envelope`, `server.py:84-87`); cancellation analysis
   added (`_gather`, `max_inflight` finally, request-log record with status 504 and no reply).
8. §4 — Fourth touch point added (documentation: `engines.md`, `docs/api.md`, README table): the repo's convention
   is that docs follow behaviour, and `/pool/status` is a new public route.
9. §5 — `SERVE_MODEL_DIR`, `SERVE_HOST`/`SERVE_PORT` removed: they duplicate `--model`/`--host`/`--port`
   (`cli.py:61-64`) and would create a second source of truth for the same settings.
10. §5 — Path keys (`LLAMACPP_BIN`, `LLAMACPP_GGUF`, `LLAMACPP_MMPROJ`, `LLAMACPP_LOG_DIR`) have no code default;
    a missing one is a `ConfigError` naming the key. The draft's table listed machine paths as defaults, which is
    exactly the guessed-path fallback that must not exist.
11. §5 — Exact `.env` parsing rules written down (quoting, no expansion, no inline comments, line-number errors,
    missing file acceptable, `read_env_file`/`load_config` split): nothing in the repository parses `.env` today,
    so the precedence and failure rules had to be specified, not implied.
12. §5 — `LLAMACPP_GPU` is exported as `CUDA_VISIBLE_DEVICES`; `--device` dropped because its value is a device
    name (`CUDA0`), not an index, so the draft's `LLAMACPP_GPU=0 --device 0` would not have worked.
13. §5 — `STARTLUX_LLAMACPP_BIDIR` added to the configuration (default `server`, applied to children and lanes,
    conflicting explicit values refused): `LlamaCppBackend` reads it from `os.environ` itself (`llamacpp.py:106`),
    so without this the lanes would silently run as `auto`/`request` and the first read-out would fail.
14. §5 — `LLAMACPP_ATTEMPTS` (2) added and `LLAMACPP_REQUEST_TIMEOUT_S` mapped to `LlamaCppBackend.timeout`:
    `request_json`'s retry behaviour (`http.py:29-49`) is part of the 502 story in §8 and the draft never said how
    the backend instances were parameterised.
15. §5 — `LLAMACPP_QUANT` validated against the GGUF file name: a free-text label that could disagree with the
    weights would lie in the status output.
16. §6 — Flag verification status made explicit: `--parallel 1`, `--ctx-checkpoints 0`, `-b/-ub`, the image flags
    are load-bearing and verified by the project's own measurements (`engines.md`/`deployment.md`);
    `--no-webui`, `--no-slots`, `-ngl 999` appear in no project doc (all exist on llama.cpp `master`) and are
    verification items at build time, with the drop-`--no-slots`-first rule; `--override-kv` is a documented
    fallback only if the GGUF lacks `qwen35.attention.causal = false`.
17. §6 — Readiness defined as `/health` 200 (or early exit → immediate failure with log tail) plus a `/props` gate
    (vision, `n_ctx` == ctx, `media_marker`, `mtmd_prompt_whole_when_non_causal`): `/health` says nothing about the
    projector or the non-causal context, and a child without patch 0003 would otherwise only warn (`llamacpp.py:137-141`)
    while silently serving split image micro-batches. Patch 0003 is now a hard startup requirement.
18. §6 — A pre-existing listener on a target port is refused, never connected to and never skipped (the draft's
    "skipping busy ports" could bind the pool to a leftover `llama-server` with the wrong model or context).
19. §7 — Growth rule rewritten: per-child VRAM measured by PID (`nvidia-smi --query-compute-apps`), stop when
    free − reserve < 1.2 × max(measured costs), the undefined `estimate_from()` removed, the global free-delta kept
    only as fallback: the draft's "cost = last measured delta" mixed unrelated processes' fluctuation into the
    cost, and its first-iteration estimate contradicted its own "no model of them" property.
20. §7/§8 — A later-start failure records a reason (OOM-shaped log tail vs anything else) instead of always being
    labelled `vram`: a bad flag or a busy port must not masquerade as a full card.
21. §8 — Failure table rows added for the events the draft missed: port busy, child exits during a request (the
    in-flight call fails with `BackendError` → 502 after `LLAMACPP_ATTEMPTS` tries; a retry landing after the
    restart is safe because calls are stateless), restart racing an in-flight call (no failover, no
    hold-until-restarted, client retries), Ctrl-C during growth.
22. §9 — `/pool/status` requires the API key when keys are configured: `/health` already hides engine detail from
    unauthenticated callers (`server.py:227-229`), and ports, PIDs and VRAM are more sensitive, so "no keys needed"
    was inconsistent.
23. §9 — `planned` dropped from the status JSON (growth is adaptive, no plan is precomputed); `size` + a recorded
    `growth_stopped` reason replace it.
24. §10 — Seams corrected: S1 split into `read_env_file` + `load_config`; S2's signature gained `start_one` (the
    draft's `plan(config, free_mb)` could not express a failing start, so "first-failure fatal" was untestable);
    S3 gained a `transport_factory` constructor parameter (mirrors `LlamaCppBackend.transport`,
    `llamacpp.py:104-115` — without it the round-robin test needs real HTTP servers); S5 pinned to state
    transitions instead of its own JSON shape (tautology risk); S6 added for the server-side 504/inflight/log
    behaviour, where a real bug would otherwise slip through.
25. §10 — Slices updated (the `/props` gate and S6 got their own cycles) and the dependency note fixed: only S3 and
    S6 need aiohttp; S4's runner probes with `urllib` as `launch.py` does, so the draft's "S4 needs aiohttp" was
    wrong.
26. §11 — Acceptance run corrected and extended: the serve command needs `--model` (`cli.py` requires it; the
    draft's step 3 was not runnable); the GGUF's `qwen35.attention.causal = false` is checked before serving; the
    image question verifies no split-micro-batch warning; a cancel-frees-slot probe was added; per-child VRAM is
    recorded by PID.
27. §12 — Risks updated: `-ub` risk reworded to `LLAMACPP_BATCH`; patch 0003 as a hard requirement and the
    cancel-frees-slot behaviour added as items the operator should confirm.
28. Status line — Marked as audited with the date; the audit changes are traceable in this section.

## 14. Revision 2 — operator corrections (2026-11-20)

The first audit had three points wrong about the deployment shape. They are corrected above, not appended as
alternatives:

1. **Parent/child, one entry point (§1, §2 #13–#15, §4).** The business process is what an operator starts; it is the
   parent of every inference child and the only reader of `.env`. A child receives argv and environment, never the
   configuration file. There is no separate launcher command and no second terminal.
2. **`.env` belongs to the business process (§5).** It carries `BACKEND`, `MODEL_DIR`, `SERVE_HOST`, `SERVE_PORT` and
   the `LLAMACPP_*` start-up parameters. `--model`, `--backend`, `--host` and `--port` stop being hard requirements;
   precedence is command line > `.env` > built-in default, so `python -m startlux_decide serve` with no arguments is
   a complete deployment.
3. **A lane moves when its child dies (§3, §8, §9, §10).** The earlier draft failed the request with a 502 and let
   the client retry. Now the pool itself routes around the failure: the call is retried on another live child, the
   question stays pinned to the new child, and the dead child leaves the live set at once. This is sound because the
   Instant folder never generates — every call is a stateless, deterministic read-out — and `BackendRequestError`
   (422) is still never retried, since another child would refuse it the same way.
4. **`lane_moves` and the `live`/`restarting`/`failed` states (§9)** make "the business process noticed and routed
   around it" observable instead of a log line nobody reads.
5. **Tests and acceptance follow (§10, §11)**: a moved lane, a non-moved 422, a no-argument start, and a kill -9
   with a request in flight that still succeeds.
6. **Log rotation stays out** (unchanged from Revision 1): research stage, logs are written and not deleted until the
   deployment is long-lived.

## 15. Gate 2 revisions

Second audit, after the operator's revision 2. Every line-level claim was re-verified against the current code;
two of revision 2's statements contradicted each other and are fixed, the rest sharpen underspecified mechanics.

1. §3 — The move rule is bounded: a call tries every live, non-suspect child **at most once**, in round-robin order
   after the failed one; a timed-out child is marked suspect before the next hop, and
   `LLAMACPP_SERVE_TIMEOUT_S` bounds the whole walk. Revision 2's "retries on another live child" had no bound —
   on a systemic failure an unbounded retry chain could out-wait even the outer 504.
2. §3 — Timeout is not proof of death, and the pool cannot classify anyway: `request_json` (`http.py:29-49`)
   collapses connection errors, timeouts and 5xx into one `BackendError`, so the response to any of them is the
   same — exclude the child (suspect) and let the runner's `poll()` decide dead vs alive. Revision 2's "died"
   wording implied a classification the code cannot make.
3. §3 — Re-admission of a suspect child is a background probe with a **tiny read-out**, not `/health`, at a fixed
   module-constant interval; without it a wedged or merely slow child is excluded forever, with it a single wedge
   cannot poison the round robin. Verification item added (§11 step 7).
4. §3 — `lane()` checks the handle's `alive()` (`poll()`) at pick time; the runner's ~1 s supervision tick
   (now specified, §8) otherwise leaves a window where a question is handed to a freshly exited child.
5. §3 — Concurrency spelled out: the pointer move is one attribute write in one event loop; the concurrent
   knock-out reads (`pipeline.py:324`) each retry independently, can count several `lane_moves` for one question,
   and serialize on the new child's single slot. Revision 2 said "the question" moves; the unit is the call.
6. §3 — The Instant-safety claim now cites both guards: `cli.py:196` (startup) and `pipeline.py:245-246`
   (per request). Revision 2 cited only the CLI check, but requests can set controls.
7. §4 — The four options becoming default-unset is specified as `default=None` + a resolution helper at the top of
   `cmd_serve`, before `load_model_folder` (`cli.py:195`); no `argparse.SUPPRESS`. Revision 2 said the options
   become "unset" but not where the resolution happens or what `None` means.
8. §4 — A `BACKEND` value from `.env` is validated against argparse's choices tuple: `cmd_serve`'s dispatch `else`
   (`cli.py:233-234`) would otherwise silently build an MLX backend for a typo'd `.env`.
9. §4 — `launch-vllm` keeps `--model` `required=True` (`cli.py:119`) and gets no `--config`: it stays out of the
   pool's scope, and a second `.env` reader contradicts decision #15.
10. §4 — The consequences of reading `.env` on every `serve` run are stated (a stray `.env` also feeds
    `SERVE_HOST`/`SERVE_PORT`/`BACKEND` to non-pool runs) instead of left to surprise.
11. §4/§5 — Duties split: the CLI helper resolves only `BACKEND`/`MODEL_DIR`/`SERVE_HOST`/`SERVE_PORT`; the pool's
    `load_config` (which requires the `LLAMACPP_*` keys) runs only in the pool branch. Otherwise a vllm run with an
    unrelated `.env` would fail for a missing `LLAMACPP_BIN`.
12. §4 — Malformed `.env` → `ConfigError` → `SystemExit`, never ignored; an explicit missing `--config` errors,
    a missing default `.env` is fine. Revision 2 required the first but did not say how it surfaces.
13. §8 — The timeout row rewritten: a timed-out call moves (it fails with 502 only when the live set is exhausted).
    Revision 2's table still said "the request fails with 502", contradicting its own movable lane.
14. §8 — Rows added for a wedged child and for a restarted child re-entering the live set only after the §6
    readiness gate; the runner's crash-detection mechanism (one ~1 s `poll()` supervision task) specified.
15. §9 — `lane_moves` counts moved **calls**, not questions (a knock-out group can move several calls of one
    question); consistent with §3's concurrency rule.
16. §10 — S3's seam gained per-child handles with `alive()` and the bounded chain as pinned behaviour; a new S4
    wedge case (a fake that accepts and never answers); slices 8 (exhausted chain, one attempt per child) and 9
    (pick-time `alive()`) added, slice 17 pins an explicit `--port` beating `SERVE_PORT`. These are the behaviours
    — move bound, wedge, precedence — where a real bug would slip through with no seam before.
17. §11 — `kill -STOP`/`kill -CONT` wedge step added (exclusion + probe re-admission on a real child); the probe's
    real-build behaviour recorded as a verification item.
18. §12 — Residuals added: a wedged child is invisible until used (up to one request timeout), and moved concurrent
    group reads serialize on one slot. Consequences accepted at research stage, written down.
19. Status line — the second audit is recorded; nothing in §1–§14's decisions was reopened (composition stays
    decided; the parent/child shape and the `.env` ownership are unchanged).

## 16. Gate 2 decisions (operator, 2026-11-20)

The three points gate 2 left open, all answered "A"/agreed and applied above:

1. **Uniform `.env` precedence (§4, §5).** One rule for every `serve` run and every key: explicit command-line value
   > `.env` > built-in default. No per-backend exception, and the `LLAMACPP_*` keys inside `load_config` follow the
   same order (real environment over the file, defaults last). The documented consequence stands: a stray `.env`
   also feeds `SERVE_HOST`/`SERVE_PORT`/`BACKEND` to a vllm run. Nothing else reads `.env`.
2. **Suspect re-admission uses a probe read-out, not `/health` (§3).** A suspect child is excluded from `lane()`
   picks at once and returns only when a tiny read-out passes; the probe repeats every interval while the child
   stays suspect, so one bad probe does not permanently exclude it. `/health` is explicitly rejected as a detector
   because a wedged `--parallel 1` slot still answers it 200.
3. **The probe interval is configuration (`LLAMACPP_PROBE_INTERVAL_S`, default 15, §5).** It was a module constant
   in gate 2; it is now a `.env` key so the exclusion window can be tuned without a rebuild, `0` disables the probe,
   and the value is range-checked like every other numeric key.

## 17. Implementation record (2026-11-20)

What landed, against the seams of §10:

| seam | module | pinned by |
|---|---|---|
| S1 config | `llamacpp_pool/config.py` (`read_env_file`, `merge_env`, `load_config`) | `tests/test_llamacpp_pool.py` slices 1 (+ the `.env` grammar) |
| S2 plan | `llamacpp_pool/plan.py` (`grow`, `StartFailed`, `GrowthResult`, `child_argv`) | slices 2–4 |
| S3 backend | `llamacpp_pool/backend.py` (`LlamaCppPool`, `PoolLane`) | slices 5–9 (injected transports) |
| S4 runner | `llamacpp_pool/runner.py` (`Runner`, `Child`, `http_json`) | slices 10–14 (real tiny HTTP servers) |
| S5 status | `llamacpp_pool/status.py` | slice 15 |
| S6 server | `server.py` (`create_app(pool_status=…, decide_timeout=…)`, `GET /pool/status`, 504 + `Retry-After`) | `tests/test_pool_server.py` |
| touch points | `cli.py` (`--config`, `None` defaults, `_resolve_serve`, pool branch) and `startlux_decide/__main__.py` | `tests/test_pool_cli.py` |

Notes that are decisions, not details:

* **`__main__.py` was added.** §4 and §11 write the deployment as `python -m startlux_decide serve`, and that form did
  not exist: the package only had the `startlux-decide` console script. The module is a two-line delegation to `cli.main`
  so the two entry points cannot diverge; the tests run both forms.
* **`_Lane.suspect` is a view of the runner `Child.suspect`**, not a second flag: the probe that re-admits a child in
  the runner therefore re-admits the lane in the same write, which is what §3's "back into the live set" needs.
* **Slice 13 pins the §3 outcome, not a 502.** A wedged child with another live child beside it does not fail the call —
  the call times out once, moves, and succeeds; `BackendError` is only reachable when every live child failed.
* **`Runner` takes one extra seam, `tick_s`** (default 1 s, production value), so the supervision tests run in about a
  second. It is not a `.env` key: it is the runner's own clock, not a deployment knob.
* **The first child's failure becomes `SystemExit` in `LlamaCppPool.start()`**, not in the runner: the runner keeps
  raising `StartFailed` (the S4 tests and the plan's "later failure stops growth" both need the typed exception), and
  the pool — the object `cmd_serve` owns — converts it so `main()` prints one line and exits 1, as §8 requires. A
  smoke run without a built `llama-server` is in the verification list below.

Verification actually performed here: `python3 -m unittest -q` → `Ran 378 tests … OK (skipped=118)`, including 17 pool
tests, 10 CLI tests, 5 server-hook tests and 4 end-to-end tests (`tests/test_pool_e2e.py`: real `Runner`,
`LlamaCppPool`, `LlamaCppBackend` and `create_app` against two fake `llama-server` children — readiness gate,
`/v1/systemone`, `/pool/status`, a killed child moving the call, and a missing binary giving a clean `SystemExit`);
`.env.example` parses through `read_env_file` and validates through `load_config`; `python -m startlux_decide --help`
lists `llamacpp-pool`; and `python -m startlux_decide serve --config .env.example` on this machine (with no built
`llama-server` present) exits 1 with `the pool could not start: process 0 failed to start …`, no traceback and no
child left behind.

**What §11 still needs, and why it was not run here.** The acceptance run needs the patched CUDA build and the two
GGUFs. On this machine `github.com` is unreachable (`gnutls_handshake()` fails, so the b11549 clone cannot be made),
`cmake` is not installed, and `/mnt/largefiles/startlux/` does not exist yet — although `www.modelscope.cn` answers and
the T10 is present. The steps remain exactly as written in §11: build, download, no-argument start, text and image
parity, `kill -9`, `kill -STOP`/`kill -CONT`, cancel-frees-slot, `Q4_K_M` count, and recording the measured numbers at
the end of this page.

## 18. Acceptance run (this machine, 2026-11-21)

Run end to end on the target box; every number below is measured, not estimated.

**Build.** llama.cpp `b11549` (commit `aa94f2086147cd4bfbcff818ce998dffce5fcb39`), patches 0001-0003 applied
(`git apply --check` clean; 0003 drifted 4 and 58 lines), `cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
-DLLAMA_CURL=OFF -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF`.
Two corrections were needed and are worth keeping: CMake otherwise picks ten CUDA architectures (50…121a) and the
build is ~4× longer for nothing on an SM 7.5 card, and `LLAMA_USE_PREBUILT_UI=ON` (the default) tries to fetch the web
UI from a Hugging Face bucket at build time, which fails offline with a `FATAL_ERROR` in `scripts/ui-assets.cmake` —
`--no-webui` means the pool never wants those assets. Build time 11 min 45 s with `-j15`, CUDA 12.9.86. The binary is
17,864 bytes because this tag links shared libraries (`libggml-cuda.so.0.26.0` is 64 MB), so `build/bin/` is the unit
to copy.

The build's `--version` is `0.6.0-dev (build 1, commit aa94f20)` and its `--help` accepts every flag of §6.

**Files** (ModelScope `StartLuxAI/StartLux-Decision-v1.1-0.8B-Instant-GGUF`, in `/mnt/largefiles/startlux/models/`):

| file | bytes | sha256 |
|---|---|---|
| Q8_0 | 811,843,168 | `40060f7f7abbe7a3a537921d892da4503f93b1d548e73eb83e5b67ce5ed91444` |
| Q4_K_M | 529,296,992 | `9a5d52f0d69e86994188aa5a58597e3d09ed602fef5c8a2d34a870b617541e94` |
| mmproj F16 | 204,986,560 | `eac9f79960ffef4ad88bfbb947eb1d1d008681e0b7fc6f2b39e831aeb8992ed0` |

Both GGUFs report `qwen35.attention.causal = False` (`gguf_dump`), so `--override-kv` is not needed.

**Pool size, measured** (Tesla T10, 15,360 MiB, `LLAMACPP_VRAM_RESERVE_MB=1024`, growth stopped by `vram` in every run):

| quant | ctx | started | per child (by PID) | free after | 
|---|---|---|---|---|
| Q8_0 | 16,384 | **4** | 2,944 MiB | 3,127 MiB |
| Q4_K_M | 16,384 | **4** | 2,676 MiB | 4,199 MiB |
| Q8_0 | 8,192 | **6** | 1,952 MiB | 3,193 MiB |
| Q4_K_M | 8,192 | **8** | 1,684 MiB | 1,433 MiB |

§7's estimate (9–10 / 12–13) did not hold: at 16K the per-child cost is dominated by the compute buffer of
`-b/-ub == ctx`, not by the weights, so Q8_0 and Q4_K_M both fit four. §12's trade is real and measured: 8K context
buys 6 (Q8_0) or 8 (Q4_K_M) children. The step from Q8_0 to Q4_K_M saves only ~270 MiB per child at 16K. Memory in
use at the Q8_0/16K steady state: 15,360 − 3,127 = 12,233 MiB, the rest being the four children's weights, KV and
compute buffers; the reserve (1,024 MiB) is what keeps the driver and any other job able to allocate.

**Parity with the single-process engine** (same prompt, same build, `--backend llamacpp` on a manual `llama-server`):

| request | pool (4 children, Q8_0/16K) | single process | 
|---|---|---|
| text, 3 typed questions | billing 0.91 / P(yes) 0.73 / level 1.52 | identical |
| image (`<image>` prompt, mmproj) | P(damaged) = 0.13 | identical |

The pool's `/health` reports `image_prompt: whole (one micro-batch)` and no "separate micro-batches" warning appears,
i.e. patch 0003 is doing its job on a real image call. Q4_K_M answers shift slightly (0.92 / 0.74 / 1.60), as
quantisation should.

**Latency and throughput** (Q8_0, 16K, one question per request unless stated):

| case | 1 child | 4 children |
|---|---|---|
| 3 typed questions (the example client) | 0.197 s | 0.207 s |
| 8 concurrent, short prompt | 0.204 s | 0.213 s |
| 8 concurrent, ~1.8k-token prompt | 1.270 s | 1.244 s |
| 16 concurrent, ~1.8k-token prompt | — | 2.358 s (single such request: 0.15 s) |

Throughput does **not** scale with the child count here: the work is prefill-bound and the GPU is the bottleneck, so
four children serialise on the card about as much as one. What the pool buys is concurrency isolation and fault
routing (below), not more tokens per second. §1's "throughput comes from the number of processes" holds only until
the GPU saturates, which for this 0.8B model at 16K it already does.

**Failures injected** (Q8_0, 16K, 4 children):

* `kill -9` in the middle of 20 concurrent requests: **20/20 answered 200**; `lane_moves` reached 2; the killed child
  left `live` at once (`suspect: true`) and was back with `restarts: 1` and a new PID ~4 s later
  (`process on port 18081 exited; restarting it` → `is live again (restart 1)`).
* `kill -STOP` (a wedge: listening, not answering) with a request in flight: that request took **180.05 s** — exactly
  one `LLAMACPP_REQUEST_TIMEOUT_S` — then moved and returned 200; `/pool/status` showed `live: 3` with that port
  `state: live, suspect: true`; `kill -CONT` brought it back to `live: 4` after ~4 s (the first probe read-out).
* Ctrl-C on the business process: every child gone, `nvidia-smi` back to 14,912 MiB free.
* Client abort after 50 ms on a long request: the next short request answered in 0.07 s, so nothing stayed stuck on
  the child's single slot. (Instant never generates a thought, so the multi-minute cancellation this step was written
  for cannot happen here; the measurement only proves the slot is free.)

**What this run changed in the design text**: §7's process-count estimate is replaced by the table above; §12's
`-b/-ub` risk is resolved (8K buys 50–100% more children); the `/pool/status` `live`/`suspect` split in §9 exists
because this run showed a wedged child would otherwise still be counted as live; and the runner now appends to a
child's log instead of truncating it, because truncation deleted exactly the crash evidence §6 reads.

**Final-code smoke.** After the log change above, the whole thing was started once more with `LLAMACPP_MAX_PROCS=1`
and the default `.env`: `/pool/status` reported `size 1, live 1, quant Q8_0, ctx 16384`, the example client returned
the same three answers, the child's log began with the new header and `pid=` line while the previous run's 23 lines
were still there, and Ctrl-C left `nvidia-smi` at 14,912 MiB free. Full test suite at that commit state:
`Ran 380 tests … OK (skipped=118)`.

## 19. Revision 3 — two clocks (2026-12-12)

The first version had one 3 s HTTP timeout per call, taken from the moment the call left the pool. Measured on this
machine with an 11K-token state and one 256x256 image (the operator's typical request): one call alone takes **2.9 s**
(~1177 tok/s), and a request with three questions produced **502 in 6.1 s** and left all four children suspect,
because each call's queueing time counted against its budget. The defect was the clock's attribution, not the pool's
size.

What changed (§3, §5, §8):

* `LLAMACPP_REQUEST_TIMEOUT_S` is the per-call **compute** budget (default 10 s) and the only thing that judges a
  child; `LLAMACPP_SERVE_TIMEOUT_S` (default 60 s) only answers 504 and never marks a child.
* One call per child (a per-lane lock, matching `--parallel 1`) so the compute clock measures compute; one GPU permit
  per computing child (`LLAMACPP_MAX_COMPUTE`, default 2) so a fixed budget stays honest — four concurrent children
  only time-slice one GPU, making each slower at the same total throughput.
* A cancelled call (the 504, or a client that gave up) cools its lane for one budget and keeps the GPU permit for that
  residue; it is never suspect (superseded by §20: cancellation now releases the lock and permit immediately).
* Pool children are built with `attempts=1`: a transport retry inside a fixed budget manufactures a suspect.

Acceptance run on this machine (4 children, Q4_K_M, 16K context, `max_compute=2`; 11K-token state plus one image,
`return_details` on):

| request | wall | server `timing_ms.wall` | result |
|---|---|---|---|
| 1 question | 2.82 s | 2813 ms | 200 |
| 3 questions | 8.35 s | 8352 ms | 200 (was 502 in 6.1 s under the old 3 s budget) |
| 7 questions | 18.88 s | 18874 ms | 200 |
| 2 x 7 questions + 1 x 1 question, all at once | block 40.6 s | 21.9–38.0 s per request | all 200 |

`lane_moves` stayed 0 and `/pool/status` reported `live 4/4`, no suspect child, before and after — including the
concurrent block that used to collapse the pool. The numbers say what the arithmetic said: a question costs ~2.7 s of
this card's GPU, so 7 questions are ~19 s and 15 queued questions ~40 s. The pool does not make one GPU faster; it
makes the wait bounded and the verdicts honest. A one-question request behind two 7-question requests waits its turn
(40.6 s in the block above): that is FIFO on a saturated GPU, not a misconfiguration. Full suite after the change:
`Ran 394 tests … OK (skipped=118)`. The two gate fixes are pinned by tests that fail when reverted: the backstop
value one, and a cancellation test whose timing covers gh-90155's real loss window (verified by mutating `_take` to a
bare `acquire` on Python 3.9.23, where that mutation wedges the semaphore and the test fails within a second).

## 20. Revision 4 — a client disconnect stops the work (2026-12-15)

A client that timed out and closed its connection used to leave the handler and the upstream generation running:
`serve` did not run aiohttp with `handler_cancellation=True`, and the pool assumed a cancelled call left the child
computing (the `cooling_until` / deferred-permit logic of §19). The GPU work was wasted and a `--parallel 1` child
stayed occupied behind a request nobody would read.

What changed (§3, §4, §8):

* `serve` runs `web.run_app(..., handler_cancellation=True)` (`cli.py`), so a client disconnect cancels the request
  handler and the cancellation unwinds through `wait_for`, `_gather`, the lane call and the aiohttp request to
  llama-server. Its TCP connection closes; llama-server sees `req.is_connection_closed`, stops reading its response
  reader and posts `SERVER_TASK_TYPE_CANCEL`.
* `server.py`'s envelope logs a cancelled request as status 499 in the access log (same fields as any other line)
  and, for a decision POST, in the request log with status 499, `"response": null` and `"cancelled": true`, then
  re-raises. Ordinary request-log lines are unchanged (no `cancelled` field).
* The pool drops `cooling_until`, its lane preference, the residue budget extension and the deferred permit release:
  a cancelled call returns its lane lock and GPU permit immediately and is never suspect (no `lane_moves`). The
  transport backstop is one compute budget plus `TRANSPORT_GRACE`.
* The accepted failure mode is a delayed upstream cancel: if a llama-server build keeps computing past the next
  call's start, a call queued behind the residue can exhaust its own compute budget and be marked suspect. The
  acceptance check is §11 step 8: disconnect mid-request, then a short request on the same child answers promptly.

Tests: `tests/test_pool_cli.py` pins the `handler_cancellation=True` argument, `tests/test_pool_server.py` closes a
real TCP connection against an `AppRunner(handler_cancellation=True)` and checks the cancellation, the 499 lines and
the released in-flight slot, and `tests/test_llamacpp_pool.py` pins cancellation at the lock, GPU-permit and compute
wait points with no cooldown and no leaked permit.
