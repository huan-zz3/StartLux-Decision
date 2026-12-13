"""Spawning, readiness probing, supervision and cleanup of the pool's ``llama-server`` children.

The runner owns the child processes; the planner (``plan.grow``) decides how many and the pool (``backend.py``) decides
where a request goes. Nothing here knows about requests except the suspect probe.

Start-up of one child is the §6 sequence: **refuse a port that already answers** (a leftover ``llama-server`` from an
earlier run may serve another model or context, and connecting to it would silently answer with the wrong model), spawn
with ``plan.child_argv``, poll ``GET /health`` once a second — checking ``poll()`` first so a child that exits is a
failed start immediately, with its log tail, rather than a waited-out timeout — and then read ``GET /props`` **once** as
the readiness gate: ``modalities.vision`` true (images are required), ``default_generation_settings.n_ctx`` equal to
``LLAMACPP_CTX``, a non-empty ``media_marker`` and ``mtmd_prompt_whole_when_non_causal`` true. That last field is patch
0003; a build without it would evaluate an image prompt in three micro-batches and silently cost accuracy, so the pool
refuses such a child instead of warning about it. A child that answers ``/health`` but fails this gate is a failed start
whose message carries the gate's complaint.

Each child's stdout and stderr go to one file under ``LLAMACPP_LOG_DIR``, opened **append-only**: a restart writes a
one-line start header (timestamp, index, port, argv — the pid follows on the next line) and keeps what the previous
process wrote, because the tail of a dead child's log is the evidence of why it died (§6 reports the last ~20 lines)
and, per §14 #6, logs are written and never deleted until the deployment is long-lived. Truncating on restart would
erase exactly the run an operator needs.

Supervision is **one asyncio task per runner**, ticking about once a second and calling ``poll()`` on every child.
There is no per-child thread and no lock: the event loop serializes the state writes. An exited child becomes
``restarting`` at once, is restarted with ``LLAMACPP_BACKOFF_S`` and the same readiness gate, and after
``LLAMACPP_RESTART_LIMIT`` consecutive failed attempts stays down as ``failed``. ``restarts`` counts restart attempts,
so a child that is given up on shows ``restarts == LLAMACPP_RESTART_LIMIT``. Restarts are serialized per child.

A child that is merely *suspect* — a lane call failed on it, but ``poll()`` says it is alive — is probed in the
background with a **tiny read-out**, not ``/health``: with ``--parallel 1`` a wedged child still answers ``/health``
200. The probe posts two letters against ``/completion`` and passes when probabilities come back; it repeats every
``LLAMACPP_PROBE_INTERVAL_S`` while the child stays suspect (``0`` disables it, and the child then returns only through
a restart). A suspect lane leaves the pool's picks immediately, so a probe failure cannot poison the round robin.

Probes use ``urllib`` rather than aiohttp, like ``launch.py``: the runner is stdlib only, and the tests need no HTTP
client beyond the standard library. The injectable seams (``spawn``, ``probe``, ``clock``, ``free_mb``, ``vram_of``)
exist so tests need neither a GPU nor a real binary; the defaults shell out to ``nvidia-smi`` and to ``subprocess``.

Any exception in ``start()`` stops everything it spawned (SIGINT, five seconds, SIGKILL) before re-raising, the
``VLLMServers.up()`` pattern: a failed start leaves nothing on the GPU. ``stop()`` is idempotent because both the
server's cleanup and ``cmd_serve``'s ``finally`` call it.
"""
from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import logging
import os
import signal
import socket
import subprocess
import time
import urllib.request

from . import plan
from .config import PoolConfig
from .status import pool_status

log = logging.getLogger(__name__)

TICK_S = 1.0                        # supervision interval
HEALTH_TIMEOUT_S = 2.0
PROPS_TIMEOUT_S = 10.0
PROBE_TIMEOUT_S = 5.0               # ceiling of one background re-admission read-out
KILL_GRACE_S = 5.0                  # SIGINT -> SIGKILL grace for the whole pool
TAIL_LINES = 20
PROBE_LETTERS = (65, 66)            # "A", "B": two letter ids, enough to tell an answer from a wedge


def http_json(url: str, body: dict | None = None, timeout: float = 5.0) -> dict:
    """GET (``body is None``) or POST one JSON document with ``urllib``; the default probe seam."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class Child:
    """One ``llama-server`` process and its supervision state.

    ``state`` is ``live``/``restarting``/``failed``. ``suspect`` is a lane signal: the child answered a request with a
    ``BackendError`` (or timed out) but ``poll()`` says it is alive, so it leaves the picks until a probe passes.
    ``cost_mb`` is its own VRAM as measured once after readiness (``None`` when the driver does not report PIDs).
    """

    def __init__(self, index: int, port: int, proc, log_path: str, clock, cost_mb: int | None = None):
        self.index, self.port, self.proc, self.log_path = index, port, proc, log_path
        self.state = "live"
        self.suspect = False
        self.restarts = 0                   # restart attempts, not successful restarts
        self.failures = 0                   # consecutive failed attempts
        self.cost_mb = cost_mb
        self.started_at = clock()
        self.task = None                    # the restart task, when one runs
        self._clock = clock

    @property
    def pid(self) -> int:
        return self.proc.pid if self.proc is not None else 0

    def alive(self) -> bool:
        """The child is in the live set and its process is still running (checked at lane pick time)."""
        return self.state == "live" and self.proc is not None and self.proc.poll() is None

    @property
    def uptime_s(self) -> int:
        """Seconds since this process became ready; 0 unless it is live."""
        return int(max(0.0, self._clock() - self.started_at)) if self.alive() else 0


def _free_mb_for_gpu(output: str, gpu: str | None) -> int:
    """Pick one free-memory number from ``nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits``
    output.

    ``gpu`` is ``LLAMACPP_GPU``, the value exported as ``CUDA_VISIBLE_DEVICES``. When it is ``None`` every GPU is
    visible and the first row is read (the historical behaviour). Otherwise the first comma-separated entry is the GPU
    index to match against the ``index`` column; a missing or non-integer index is an explicit error, never a fallback
    to GPU 0.
    """
    lines = [line for line in output.splitlines() if line.strip()]
    if gpu is None:
        if not lines:
            raise RuntimeError(f"nvidia-smi returned no GPU rows (LLAMACPP_GPU unset): {output!r}")
        return int(lines[0].split(",")[-1].strip())
    index_text = gpu.split(",")[0].strip()
    try:
        wanted = int(index_text)
    except ValueError:
        raise ValueError(f"LLAMACPP_GPU {gpu!r}: first entry {index_text!r} is not a GPU index; "
                         f"nvidia-smi output: {output!r}") from None
    for line in lines:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        if index == wanted:
            return int(parts[1])
    raise RuntimeError(f"nvidia-smi reports no GPU index {wanted} (LLAMACPP_GPU={gpu!r}); output: {output!r}")


class Runner:
    """The child processes of one pool (module docstring).

    `spawn(argv, env, log_path) -> process` starts one child; the process must expose ``pid``, ``poll()``,
    ``send_signal(sig)``, ``kill()`` and ``wait(timeout=None)``. `probe(url, body, timeout) -> dict` is one HTTP JSON
    call. `free_mb() -> int` and `vram_of(pid) -> int | None` measure the GPU. `tick_s` is the supervision interval and
    exists for tests; production keeps the one-second tick.
    """

    def __init__(self, config: PoolConfig, *, spawn=None, probe=None, clock=None, free_mb=None, vram_of=None,
                 tick_s: float = TICK_S):
        self.config = config
        self._spawn = spawn or self._spawn_process
        self._probe = probe or http_json
        self._clock = clock or time.monotonic
        self._free = free_mb or self._nvidia_free_mb
        self._vram = vram_of or self._nvidia_vram_of
        self.tick_s = tick_s
        self.children: list[Child] = []
        self.growth_stopped: str | None = None
        self.lane_moves = 0                 # the runner has no lanes; the pool's counter is what /pool/status reports
        self._task = None
        self._stopped = False
        self._probed: dict[int, float] = {}

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        """Grow the pool, then start supervising it (module docstring). Any exception stops what was spawned."""
        os.makedirs(self.config.log_dir, exist_ok=True)
        try:
            result = await asyncio.to_thread(plan.grow, self.config, self._free, self._start_child)
        except BaseException:
            await asyncio.to_thread(self._stop_children)
            raise
        self.growth_stopped = result.growth_stopped
        log.info("llamacpp-pool: %d process(es) started; growth stopped by %s", result.started,
                 result.growth_stopped or "the process cap")
        self._task = asyncio.create_task(self._supervise(), name="llamacpp-pool-supervisor")

    async def stop(self) -> None:
        """Stop every child and the supervision task. Idempotent (the server and ``cmd_serve`` both call it)."""
        if self._stopped:
            return
        self._stopped = True
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        for child in self.children:
            if child.task is not None:
                child.task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await child.task
                child.task = None
        await asyncio.to_thread(self._stop_children)

    def handles(self) -> tuple[Child, ...]:
        """The children that started, in port order."""
        return tuple(sorted(self.children, key=lambda child: child.port))

    def status(self) -> dict:
        """The ``/pool/status`` document (§9)."""
        return pool_status(self)

    def vram_free_mb(self) -> int:
        """Free device memory in MB of the GPU ``LLAMACPP_GPU`` names, or of the first visible one when it is unset:
        one ``nvidia-smi`` call (or the injected measurement)."""
        return int(self._free())

    # ------------------------------------------------------------------ growing
    def _start_child(self, index: int) -> Child:
        """Spawn, wait for the readiness gate and measure one child; on any failure kill it and raise StartFailed."""
        port = self.config.base_port + index
        if self._port_answers(port):
            raise plan.StartFailed(index, "port busy",
                                   f"port {port} already answers before the pool started: a leftover llama-server is "
                                   "never used (it may serve another model or context); stop it first")
        child = self._spawn_child(index, port)
        try:
            self._wait_ready(child)
            child.cost_mb = self._vram(child.pid)               # its own VRAM, measured once after readiness
        except BaseException:
            self._stop_proc(child.proc)
            raise
        child.started_at = self._clock()
        self.children.append(child)
        log.info("llamacpp-pool: process %d on port %d (pid %d) is ready", index, port, child.pid)
        return child

    def _spawn_child(self, index: int, port: int) -> Child:
        argv = plan.child_argv(self.config, port)
        env = dict(os.environ)
        if self.config.gpu:
            env["CUDA_VISIBLE_DEVICES"] = self.config.gpu
        env["STARTLUX_LLAMACPP_BIDIR"] = self.config.bidir
        log_path = os.path.join(self.config.log_dir, f"llama_{index}_{port}.log")
        try:
            proc = self._spawn(argv, env, log_path)
        except OSError as e:
            raise plan.StartFailed(index, "start failed", f"could not start {self.config.binary}: {e}") from None
        return Child(index, port, proc, log_path, self._clock)

    def _wait_ready(self, child: Child) -> None:
        """``/health`` every second (early exit on ``poll()``), then the one ``/props`` gate (§6)."""
        base = f"http://127.0.0.1:{child.port}"
        deadline = self._clock() + self.config.ready_timeout_s
        while True:
            code = child.proc.poll()
            if code is not None:
                raise plan.StartFailed(child.index, "start failed",
                                       f"exited with code {code} before it was ready; last lines:\n{self._tail(child)}")
            try:
                self._probe(base + "/health", None, HEALTH_TIMEOUT_S)
                break
            except Exception:
                pass
            if self._clock() >= deadline:
                raise plan.StartFailed(child.index, "start failed",
                                       f"no /health answer within {self.config.ready_timeout_s:g} s; last lines:\n"
                                       f"{self._tail(child)}")
            time.sleep(1.0)
        try:
            props = self._probe(base + "/props", None, PROPS_TIMEOUT_S)
        except Exception as e:
            raise plan.StartFailed(child.index, "start failed",
                                   f"answered /health but /props failed: {e}; last lines:\n"
                                   f"{self._tail(child)}") from None
        problem = self._props_problem(props)
        if problem:
            raise plan.StartFailed(child.index, "start failed",
                                   f"answered /health but the readiness gate refused it: {problem}; last lines:\n"
                                   f"{self._tail(child)}")

    def _props_problem(self, props: dict) -> str | None:
        """Why ``/props`` does not prove a child can serve an Instant model with images; ``None`` when it does."""
        props = props if isinstance(props, dict) else {}
        vision = bool((props.get("modalities") or {}).get("vision"))
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        marker = props.get("media_marker")
        whole = bool(props.get("mtmd_prompt_whole_when_non_causal"))
        problems = []
        if not vision:
            problems.append("modalities.vision is not true (start llama-server with --mmproj)")
        if n_ctx != self.config.ctx:
            problems.append(f"default_generation_settings.n_ctx is {n_ctx}, LLAMACPP_CTX is {self.config.ctx}")
        if not marker:
            problems.append("no media_marker")
        if not whole:
            problems.append("mtmd_prompt_whole_when_non_causal is not true (patch 0003 is missing: image prompts "
                            "would be read in separate micro-batches)")
        return "; ".join(problems) or None

    def _port_answers(self, port: int) -> bool:
        """True when something already listens on the port (a connect succeeds, whatever it would answer)."""
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                return True
        except OSError:
            return False

    # ------------------------------------------------------------------ supervision
    async def _supervise(self) -> None:
        while True:
            await asyncio.sleep(self.tick_s)
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception:                       # a supervision bug must not kill the whole pool
                log.exception("llamacpp-pool: supervision tick failed")

    async def _tick(self) -> None:
        for child in list(self.children):
            if child.state == "failed":
                continue
            if child.proc is not None and child.proc.poll() is not None:
                if child.state == "live":
                    child.state = "restarting"
                    child.suspect = True
                    log.warning("llamacpp-pool: process on port %d exited; restarting it", child.port)
                if child.task is None or child.task.done():
                    child.task = asyncio.create_task(self._restart(child), name=f"llamacpp-restart-{child.port}")
                continue
            if child.state == "live" and child.suspect and self.config.probe_interval_s > 0:
                await self._maybe_probe(child)

    async def _restart(self, child: Child) -> None:
        """Backoff restart with the readiness gate; ``failed`` after ``restart_limit`` consecutive failures."""
        try:
            while child.failures < self.config.restart_limit:
                delay = self.config.backoff_s[min(child.failures, len(self.config.backoff_s) - 1)]
                await asyncio.sleep(delay)
                child.restarts += 1
                try:
                    await asyncio.to_thread(self._respawn, child)
                except plan.StartFailed as failure:
                    child.failures += 1
                    log.warning("llamacpp-pool: restart of the process on port %d failed (%d/%d): %s", child.port,
                                child.failures, self.config.restart_limit, failure.log_tail.splitlines()[-1:])
                    continue
                child.failures = 0
                child.state = "live"
                child.suspect = False
                child.started_at = self._clock()
                log.info("llamacpp-pool: process on port %d is live again (restart %d)", child.port, child.restarts)
                return
            child.state = "failed"
            log.error("llamacpp-pool: process on port %d failed %d times; leaving it down", child.port,
                      child.restarts)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("llamacpp-pool: restart of the process on port %d crashed", child.port)
            child.state = "failed"

    def _respawn(self, child: Child) -> None:
        """Spawn a replacement on the same port and wait for the readiness gate; kills it on failure."""
        if self._port_answers(child.port):
            raise plan.StartFailed(child.index, "port busy",
                                   f"port {child.port} answers again before the restart; refusing a foreign listener")
        replacement = self._spawn_child(child.index, child.port)
        child.proc, child.log_path = replacement.proc, replacement.log_path
        try:
            self._wait_ready(child)
        except BaseException:
            self._stop_proc(child.proc)
            raise

    async def _maybe_probe(self, child: Child) -> None:
        now = self._clock()
        last = self._probed.get(child.index)
        if last is not None and now - last < self.config.probe_interval_s:
            return
        self._probed[child.index] = now
        ok = await asyncio.to_thread(self._probe_readout, child)
        if ok:
            child.suspect = False
            log.info("llamacpp-pool: the probe read-out passed on port %d; back in the live set", child.port)
        else:
            log.debug("llamacpp-pool: the probe read-out failed on port %d; still suspect", child.port)

    def _probe_readout(self, child: Child) -> bool:
        """The tiny read-out (§3): two letters, one token. A wedge keeps ``/health`` 200 but cannot answer this."""
        body = {"prompt": "ab", "n_predict": 1, "n_probs": 2, "post_sampling_probs": True, "top_k": 2,
                "logit_bias": [[t, 100.0] for t in PROBE_LETTERS], "cache_prompt": False,
                "temperature": 1.0, "top_p": 1.0, "min_p": 0.0, "seed": 0}
        timeout = min(PROBE_TIMEOUT_S, self.config.request_timeout_s)
        try:
            out = self._probe(f"http://127.0.0.1:{child.port}/completion", body, timeout)
        except Exception:
            return False
        return isinstance(out, dict) and bool(out.get("completion_probabilities") or out.get("probs"))

    # ------------------------------------------------------------------ cleanup and diagnostics
    def _tail(self, child: Child) -> str:
        try:
            with open(child.log_path, errors="replace") as f:
                return "".join(f.readlines()[-TAIL_LINES:])
        except OSError:
            return "(no log)"

    def _stop_children(self) -> None:
        for child in self.children:
            if child.proc is not None:
                with contextlib.suppress(OSError):
                    child.proc.send_signal(signal.SIGINT)
        deadline = time.monotonic() + KILL_GRACE_S
        for child in self.children:
            if child.proc is None:
                continue
            try:
                child.proc.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        for child in self.children:
            if child.proc is not None and child.proc.poll() is None:
                with contextlib.suppress(OSError):
                    child.proc.kill()
                with contextlib.suppress(Exception):
                    child.proc.wait()
        self.children.clear()

    def _stop_proc(self, proc) -> None:
        if proc is None:
            return
        with contextlib.suppress(OSError):
            proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(Exception):
                proc.wait()

    # ------------------------------------------------------------------ default seams
    @staticmethod
    def _spawn_process(argv, env, log_path):
        """Start one child with its output appended to `log_path`, after a one-line start header (module docstring)."""
        stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        index = os.path.basename(log_path).split("_")[1]        # llama_<index>_<port>.log, the scheme of _spawn_child
        port = argv[argv.index("--port") + 1]
        command = " ".join(argv).encode("ascii", "backslashreplace").decode("ascii")
        with open(log_path, "a") as log_file:
            log_file.write(f"=== {stamp} index={index} port={port} argv={command}\n")
            log_file.flush()                                    # the header precedes anything the child writes
            proc = subprocess.Popen(argv, env=env, stdout=log_file, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            # The pid only exists after the spawn, so it follows the header on its own line: appending it to the header
            # would race the child's first output and could split the header line.
            log_file.write(f"pid={proc.pid}\n")
            log_file.flush()
        return proc

    def _nvidia_free_mb(self) -> int:
        """Free memory in MB of the GPU ``LLAMACPP_GPU`` names (its first index), or of the first visible GPU when it
        is unset: one ``nvidia-smi`` call, parsed by ``_free_mb_for_gpu``."""
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True)
        return _free_mb_for_gpu(out.stdout, self.config.gpu)

    @staticmethod
    def _nvidia_vram_of(pid: int) -> int | None:
        """The child's own allocation by PID; ``None`` when the driver does not report it (the global delta is then
        the fallback in ``plan.grow``)."""
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=30)
        except OSError:
            return None
        if out.returncode != 0:
            return None
        for line in out.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) == 2 and parts[0] == str(pid):
                try:
                    return int(parts[1])
                except ValueError:
                    return None
        return None
