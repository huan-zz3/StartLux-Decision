"""The llama.cpp process pool: config (S1), growth (S2), lanes and the move chain (S3), the runner over fake servers
(S4) and the status semantics (S5).

Every test is a public boundary of the subpackage: no test reaches into a module's private functions, except the one
log-append test, which calls ``Runner._spawn_process`` because the injectable ``spawn`` seam replaces exactly that
method (the statics are not otherwise reachable through the seam), and ``_free_mb_for_gpu``, a pure parser tested
directly because the GPU it reads cannot be faked through a seam. Two more private touches are unavoidable: ``_take``
has no public alias (the cancellation helper is only reachable directly), and the built child's transport timeout is
read through ``pool._lanes[0].backend`` because the pool exposes no accessor for it (``LlamaCppBackend.timeout`` itself
is public). S3 injects a
transport per lane (``LlamaCppBackend`` already accepts one), so the round robin and the move chain are pinned without
HTTP servers; S4 runs real tiny HTTP servers (one thread each) and the runner's own ``urllib`` probes, so no model, no
GPU and no aiohttp are needed. ``spawn``, ``free_mb`` and ``vram_of`` are the runner's seams.

The suite follows the vertical slices of docs/llamacpp_pool.md §10, slices 1–15. Slices 16 (server 504) and 17
(``cmd_serve``) belong to the other lane.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import shutil
import signal
import socket
import sys
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from startlux_decide.backends.base import BackendError, BackendRequestError
from startlux_decide.backends.fake import FakeTokenizer
from startlux_decide.llamacpp_pool import ConfigError, LlamaCppPool, PoolConfig
from startlux_decide.llamacpp_pool.backend import TRANSPORT_GRACE, _take
from startlux_decide.llamacpp_pool.config import load_config, merge_env, read_env_file
from startlux_decide.llamacpp_pool.plan import GrowthResult, StartFailed, child_argv, grow
from startlux_decide.llamacpp_pool.runner import Runner, _free_mb_for_gpu, http_json
from startlux_decide.llamacpp_pool.status import pool_status

CTX = 1024
LETTERS = [65, 66]

# The runner reports restarts and failed starts at WARNING/ERROR, which is what an operator wants. These tests drive
# those paths on purpose, so keep the expected noise out of the unittest output.
logging.getLogger("startlux_decide.llamacpp_pool").setLevel(logging.CRITICAL)


# ----------------------------------------------------------------------------- helpers
def config(**over) -> PoolConfig:
    """A valid PoolConfig; every field is explicit, and tests override one or two at a time."""
    values = dict(
        backend="llamacpp-pool", model_dir="/models/instant", serve_host="127.0.0.1", serve_port=8090,
        binary="/opt/llama-server", gguf="/models/model-Q8_0.gguf", mmproj="/models/mmproj-F16.gguf",
        quant="Q8_0", ctx=CTX, batch=CTX, gpu=None, base_port=18081, max_procs=0, vram_reserve_mb=0,
        ready_timeout_s=5.0, request_timeout_s=5.0, serve_timeout_s=10.0, attempts=1, max_compute=2,
        restart_limit=3,
        backoff_s=(1.0, 2.0, 4.0), probe_interval_s=0.0,
        log_dir=tempfile.mkdtemp(prefix="llamacpp_pool_logs_"), bidir="server",
    )
    values.update(over)
    return PoolConfig(**values)


def env_values(**over) -> dict:
    """A minimal complete environment for `load_config`."""
    values = {"BACKEND": "llamacpp-pool", "MODEL_DIR": "/models/instant",
              "LLAMACPP_BIN": "/opt/llama-server", "LLAMACPP_GGUF": "/models/model-Q8_0.gguf",
              "LLAMACPP_MMPROJ": "/models/mmproj-F16.gguf", "LLAMACPP_QUANT": "Q8_0",
              "LLAMACPP_LOG_DIR": "/var/log/llamacpp"}
    values.update(over)
    return values


def free_run(count: int) -> int:
    """A base port with `count` consecutive free ports (the runner binds base_port + index)."""
    for _ in range(200):
        base = random.randint(20000, 60000)
        held = []
        try:
            for port in range(base, base + count):
                sock = socket.socket()
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
                held.append(sock)
            return base
        except OSError:
            continue
        finally:
            for sock in held:
                sock.close()
    raise RuntimeError("no run of free ports")


class Handle:
    """The duck type `plan.grow` reads: `cost_mb`, and (for the pool) a port and `alive()`.

    The status fields are here so a test can assert through ``pool.status()`` (the public boundary) instead of
    reaching into ``pool._lanes``; ``suspect`` lives on the handle because ``_Lane`` writes it there when present.
    """

    def __init__(self, port: int, cost_mb: int | None = 500):
        self.port = port
        self.cost_mb = cost_mb
        self.up = True
        self.suspect = False
        self.pid = 40000 + port
        self.restarts = 0
        self.uptime_s = 0

    @property
    def state(self) -> str:
        return "live" if self.up else "failed"

    def alive(self) -> bool:
        return self.up


class StubRunner:
    """The runner surface `LlamaCppPool` needs, without starting anything."""

    def __init__(self, handles):
        self._handles = list(handles)
        self.growth_stopped = None
        self.lane_moves = 0
        self.started = False
        self.stopped = False

    async def start(self):
        self.started = True

    async def stop(self):
        self.stopped = True

    def handles(self):
        return tuple(self._handles)

    def vram_free_mb(self):
        return 0


# ----------------------------------------------------------------------------- S1: config
class ConfigTest(unittest.TestCase):
    def test_slice01_defaults_validation_and_precedence(self):
        cfg = load_config(env_values())
        self.assertEqual((cfg.backend, cfg.model_dir, cfg.serve_host, cfg.serve_port),
                         ("llamacpp-pool", "/models/instant", "127.0.0.1", 8090))
        self.assertEqual((cfg.ctx, cfg.batch, cfg.base_port, cfg.max_procs), (16384, 16384, 18081, 0))
        self.assertEqual((cfg.vram_reserve_mb, cfg.ready_timeout_s, cfg.request_timeout_s, cfg.serve_timeout_s),
                         (1024, 90.0, 10.0, 60.0))
        self.assertEqual((cfg.attempts, cfg.max_compute, cfg.restart_limit, cfg.backoff_s, cfg.probe_interval_s),
                         (1, 2, 3, (1.0, 2.0, 4.0), 15.0))
        self.assertEqual((cfg.bidir, cfg.gpu), ("server", None))

        cfg = load_config(env_values(LLAMACPP_CTX="4096", SERVE_PORT="9000", LLAMACPP_GPU="0"))
        self.assertEqual((cfg.ctx, cfg.batch, cfg.serve_port, cfg.gpu), (4096, 4096, 9000, "0"))
        self.assertEqual(load_config(env_values(LLAMACPP_CTX="4096", LLAMACPP_BATCH="2048")).batch, 2048)

        with self.assertRaises(ConfigError) as raised:          # no guessed path
            load_config({k: v for k, v in env_values().items() if k != "LLAMACPP_BIN"})
        self.assertIn("LLAMACPP_BIN", str(raised.exception))
        with self.assertRaises(ConfigError) as raised:
            load_config(env_values(LLAMACPP_LOG_DIR="   "))
        self.assertIn("LLAMACPP_LOG_DIR", str(raised.exception))

        for bad, key in ((dict(LLAMACPP_CTX="100"), "LLAMACPP_CTX"), (dict(SERVE_PORT="80"), "SERVE_PORT"),
                         (dict(LLAMACPP_ATTEMPTS="0"), "LLAMACPP_ATTEMPTS"),
                         (dict(LLAMACPP_MAX_COMPUTE="0"), "LLAMACPP_MAX_COMPUTE"),
                         (dict(LLAMACPP_PROBE_INTERVAL_S="-1"), "LLAMACPP_PROBE_INTERVAL_S"),
                         (dict(LLAMACPP_READY_TIMEOUT_S="0"), "LLAMACPP_READY_TIMEOUT_S"),
                         (dict(LLAMACPP_QUANT="Q4_K_M"), "LLAMACPP_QUANT"),
                         (dict(STARTLUX_LLAMACPP_BIDIR="auto"), "STARTLUX_LLAMACPP_BIDIR")):
            with self.subTest(bad=bad), self.assertRaises(ConfigError) as raised:
                load_config(env_values(**bad))
            self.assertIn(key, str(raised.exception))

        self.assertEqual(load_config(env_values(LLAMACPP_MAX_COMPUTE="1")).max_compute, 1)

        self.assertEqual(load_config(env_values(LLAMACPP_BACKOFF_S="2, 4")).backoff_s, (2.0, 4.0))
        self.assertEqual(load_config(env_values(LLAMACPP_BACKOFF_S="")).backoff_s, (1.0, 2.0, 4.0))
        for bad in ("0,1", "1,,2", "x"):
            with self.subTest(bad=bad), self.assertRaises(ConfigError) as raised:
                load_config(env_values(LLAMACPP_BACKOFF_S=bad))
            self.assertIn("LLAMACPP_BACKOFF_S", str(raised.exception))
        self.assertEqual(load_config(env_values(LLAMACPP_PROBE_INTERVAL_S="0")).probe_interval_s, 0.0)
        self.assertEqual(load_config(env_values(STARTLUX_LLAMACPP_BIDIR="off")).bidir, "off")
        self.assertIsNone(load_config({k: v for k, v in env_values().items() if k != "MODEL_DIR"}).model_dir)

        # the real environment wins over the file; the file wins over nothing else
        merged = merge_env({"SERVE_PORT": "9000", "BACKEND": "llamacpp-pool"}, {"SERVE_PORT": "9100"})
        self.assertEqual(merged, {"SERVE_PORT": "9100", "BACKEND": "llamacpp-pool"})

    def test_read_env_file_rules(self):
        path = os.path.join(tempfile.mkdtemp(prefix="llamacpp_env_"), ".env")
        with open(path, "w") as f:
            f.write("# a comment\n\nexport KEY=value\nexport QUOTED='a b'\nBARE=\"c\"\nSPACED = x = y\n"
                    "HASH=value # not a comment\n")
        values = read_env_file(path)
        self.assertEqual(values, {"KEY": "value", "QUOTED": "a b", "BARE": "c", "SPACED": "x = y",
                                  "HASH": "value # not a comment"})
        self.assertEqual(read_env_file(os.path.join(os.path.dirname(path), "absent.env")), {})

        with open(path, "w") as f:
            f.write("GOOD=1\n\nBROKEN LINE\n")
        with self.assertRaises(ConfigError) as raised:
            read_env_file(path)
        self.assertIn("line 3", str(raised.exception))

        raw = os.path.join(os.path.dirname(path), "binary.env")
        with open(raw, "wb") as f:
            f.write(b"KEY=\xff\xfe\n")
        with self.assertRaises(ConfigError):
            read_env_file(raw)


class NvidiaFreeTest(unittest.TestCase):
    """`_free_mb_for_gpu` picks the row for `LLAMACPP_GPU`; no GPU or nvidia-smi call is involved."""

    ROWS = "0, 1525\n1, 2855\n2, 14912\n"

    def test_unset_gpu_reads_the_first_row(self):
        self.assertEqual(_free_mb_for_gpu(self.ROWS, None), 1525)

    def test_named_gpu_reads_matching_index(self):
        self.assertEqual(_free_mb_for_gpu(self.ROWS, "2"), 14912)

    def test_visible_list_takes_its_first_index(self):
        self.assertEqual(_free_mb_for_gpu(self.ROWS, "0,1"), 1525)

    def test_missing_index_is_an_error(self):
        with self.assertRaises(RuntimeError) as raised:
            _free_mb_for_gpu(self.ROWS, "3")
        self.assertIn("3", str(raised.exception))
        self.assertIn("0, 1525", str(raised.exception))

    def test_non_integer_index_is_an_error(self):
        with self.assertRaises(ValueError):
            _free_mb_for_gpu(self.ROWS, "x")


# ----------------------------------------------------------------------------- S2: plan
class PlanTest(unittest.TestCase):
    def test_slice02_single_process_and_port_sequence(self):
        seen = []

        def start_one(index):
            seen.append(index)
            return Handle(18081 + index, 500)

        result = grow(config(max_procs=1), lambda: 100000, start_one)
        self.assertEqual(result, GrowthResult(started=1, costs_mb=(500,), growth_stopped=None))
        self.assertEqual(seen, [0])

        argv = child_argv(config(base_port=18081), 18081)
        self.assertEqual(argv, ["/opt/llama-server", "--model", "/models/model-Q8_0.gguf",
                                "--mmproj", "/models/mmproj-F16.gguf", "--parallel", "1", "--ctx-checkpoints", "0",
                                "--ctx-size", str(CTX), "-b", str(CTX), "-ub", str(CTX),
                                "--image-min-tokens", "64", "--image-max-tokens", "1024",
                                "--host", "127.0.0.1", "--port", "18081", "-ngl", "999", "--no-webui", "--no-slots"])

    def test_slice03_stop_rule_and_cap(self):
        seen = []

        def start_one(index):
            seen.append(index)
            return Handle(18081 + index, 1000)

        free = lambda: 5000 - 1000 * len(seen)              # the card fills as children start
        result = grow(config(vram_reserve_mb=1024), free, start_one)
        self.assertEqual(result.started, 3)
        self.assertEqual(result.costs_mb, (1000, 1000, 1000))
        self.assertEqual(result.growth_stopped, "vram")
        self.assertEqual(seen, [0, 1, 2])

        seen.clear()
        result = grow(config(max_procs=2), lambda: 100000, start_one)
        self.assertEqual((result.started, result.growth_stopped, seen), (2, None, [0, 1]))

    def test_slice04_first_failure_fatal_later_failure_stops_growth(self):
        seen = []

        def fatal(index):
            seen.append(index)
            raise StartFailed(0, "port busy", "port 18081 already answers")

        with self.assertRaises(StartFailed) as raised:
            grow(config(), lambda: 100000, fatal)
        self.assertEqual(raised.exception.reason, "port busy")
        self.assertEqual(seen, [0])

        def later(index):
            seen.append(index)
            if index == 0:
                return Handle(18081, 500)
            raise StartFailed(index, "vram", "CUDA error: out of memory (tried to allocate 512.00 MiB)")

        seen.clear()
        result = grow(config(), lambda: 100000, later)
        self.assertEqual((result.started, result.growth_stopped, seen), (1, "vram", [0, 1]))

        # a "vram" label without an OOM-shaped tail is not allowed to disguise a crash
        labelled = StartFailed(1, "vram", "Segmentation fault (core dumped)")
        self.assertEqual(labelled.reason, "start failed")
        self.assertIn("Segmentation fault", str(labelled))

        result = grow(config(), lambda: 100000, lambda index: Handle(18081 + index, 500)
                      if index == 0 else (_ for _ in ()).throw(StartFailed(index, "start failed", "bad flag")))
        self.assertEqual(result.growth_stopped, "start failed")


# ----------------------------------------------------------------------------- S3: lanes
class FakeChild:
    """A transport per lane. It answers /props for `start()`, /completion for a read-out, and can fail either way.

    ``delay`` makes a completion take time (the pool's concurrency and timeout tests need it) and ``flight`` is a shared
    ``{"now", "max"}`` counter so a test can observe how many children computed at the same instant. ``residue`` is how
    long a cancelled call still holds the GPU, simulating a child that stops some time after the connection closes.
    """

    def __init__(self, ctx=CTX, flight=None):
        self.calls = []
        self.fail = None                                     # None | "error" | "request"
        self.delay = 0.0
        self.residue = 0.0
        self.flight = flight if flight is not None else {"now": 0, "max": 0}
        self.props = {"default_generation_settings": {"n_ctx": ctx}, "modalities": {"vision": True},
                      "media_marker": "<__media__>", "mtmd_prompt_whole_when_non_causal": True}

    async def __call__(self, url, body):
        self.calls.append((url, body))
        if url.endswith("/props"):
            return self.props
        if self.fail == "error":
            raise BackendError(f"{url}: connection refused")
        if self.fail == "request":
            raise BackendRequestError("the prompt is longer than the context")
        self.flight["now"] += 1
        self.flight["max"] = max(self.flight["max"], self.flight["now"])
        released = False
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            ids = [t for t, _ in (body.get("logit_bias") or [])] or LETTERS
            return {"content": "A", "completion_probabilities": [{"id": ids[0], "top_probs":
                    [{"id": t, "token": "x", "prob": 1.0 / len(ids)} for t in ids]}]}
        except asyncio.CancelledError:
            if self.residue:
                asyncio.get_running_loop().call_later(self.residue, self._leave)
                released = True
            raise
        finally:
            if not released:
                self._leave()

    def _leave(self):
        self.flight["now"] -= 1

    def completions(self):
        return [(url, body) for url, body in self.calls if url.endswith("/completion")]


def make_pool(count, ctx=CTX, **over):
    handles = [Handle(18081 + i) for i in range(count)]
    flight = {"now": 0, "max": 0}
    children = {handle.port: FakeChild(ctx, flight) for handle in handles}
    runner = StubRunner(handles)
    pool = LlamaCppPool(config(ctx=ctx, **over), FakeTokenizer(), runner=runner,
                        transport_factory=lambda url: children[int(url.rsplit(":", 1)[1])])
    return pool, handles, children, runner


class LaneTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pools = []

    async def asyncTearDown(self):
        for pool in self.pools:
            await pool.close()

    def pool(self, count, **over):
        pool, handles, children, runner = make_pool(count, **over)
        self.pools.append(pool)
        return pool, handles, children

    async def test_slice05_one_address_lane_is_stable(self):
        pool, handles, children = self.pool(1)
        await pool.start()
        self.assertEqual(pool.context_length, CTX)
        lane = pool.lane()
        first = await lane.readout("ab", LETTERS)
        second = await lane.readout("cd", LETTERS)
        self.assertEqual(first, second)                      # deterministic, same child
        self.assertEqual([url for url, _ in children[18081].completions()],
                         ["http://127.0.0.1:18081/completion"] * 2)
        self.assertEqual(pool.lane_moves, 0)
        self.assertIs(pool.lane().backend, lane.backend)

    async def test_slice06_two_addresses_pin_one_question(self):
        pool, handles, children = self.pool(2)
        await pool.start()
        first, second = pool.lane(), pool.lane()
        await first.readout("ab", LETTERS)
        await first.readout("cd", LETTERS)
        await second.readout("ef", LETTERS)
        ports = {url.rsplit(":", 1)[1] for url, _ in children[18081].completions()}
        other = {url.rsplit(":", 1)[1] for url, _ in children[18082].completions()}
        self.assertEqual(len(ports), 1, "one question must stay on one child")
        self.assertEqual(len(other), 1)
        self.assertNotEqual(ports, other)
        self.assertEqual((len(children[18081].completions()), len(children[18082].completions())), (2, 1))

    async def test_slice07_dead_address_moves_and_pins(self):
        pool, handles, children = self.pool(2)
        await pool.start()
        lane = pool.lane()
        children[18081].fail = "error"
        z = await lane.readout("ab", LETTERS)
        self.assertEqual(len(z), 2)
        self.assertEqual(pool.lane_moves, 1)
        self.assertEqual(len(children[18081].completions()), 1)      # exactly one failed attempt
        before = len(children[18082].completions())
        await lane.readout("cd", LETTERS)                              # no second failed attempt
        self.assertEqual((len(children[18081].completions()), len(children[18082].completions())),
                         (1, before + 1))
        self.assertEqual({url for url, _ in children[18082].completions()}, {"http://127.0.0.1:18082/completion"})
        # the dead child has left the picks: only the live one answers now
        self.assertEqual(pool.lane().backend.url, "http://127.0.0.1:18082")

    async def test_slice08_request_error_not_moved_and_exhausted_chain(self):
        pool, handles, children = self.pool(2)
        await pool.start()
        lane = pool.lane()
        children[18081].fail = "request"
        with self.assertRaises(BackendRequestError):
            await lane.readout("too long", LETTERS)
        self.assertEqual(children[18082].completions(), [])
        self.assertEqual(pool.lane_moves, 0)

        pool, handles, children = self.pool(2)                        # a fresh pool: neither child is suspect
        await pool.start()
        lane = pool.lane()
        children[18081].fail = children[18082].fail = "error"
        with self.assertRaises(BackendError) as raised:
            await lane.readout("ab", LETTERS)
        self.assertIn("every live child failed", str(raised.exception))
        self.assertEqual((len(children[18081].completions()), len(children[18082].completions())), (1, 1))

        for handle in handles:
            handle.up = False
        with self.assertRaises(BackendError) as raised:
            pool.lane()
        self.assertIn("no live processes", str(raised.exception))

    async def test_slice09_dead_handle_never_picked(self):
        pool, handles, children = self.pool(2)
        await pool.start()
        handles[0].up = False
        for _ in range(3):
            lane = pool.lane()
            self.assertEqual(lane.backend.url, "http://127.0.0.1:18082")
            await lane.readout("ab", LETTERS)
        self.assertEqual(children[18081].completions(), [])
        self.assertEqual(len(children[18082].completions()), 3)

    async def test_two_calls_on_one_lane_never_overlap(self):
        pool, handles, children = self.pool(1)                   # children default to max_compute=2
        await pool.start()
        lane = pool.lane()
        children[18081].delay = 0.05
        results = await asyncio.gather(lane.readout("ab", LETTERS), lane.readout("cd", LETTERS))
        self.assertEqual([len(result) for result in results], [2, 2])
        self.assertEqual(children[18081].flight["max"], 1, "the child's lock must serialize its calls")

    async def test_max_compute_caps_concurrent_children(self):
        pool, handles, children = self.pool(4, max_compute=2)
        await pool.start()
        for child in children.values():
            child.delay = 0.05
        lanes = [pool.lane() for _ in range(4)]                  # four different children
        await asyncio.gather(*(lane.readout("ab", LETTERS) for lane in lanes))
        self.assertEqual(children[18081].flight["max"], 2, "two permits, no more")

    async def test_max_compute_serializes_pinned_lanes_without_deadlock(self):
        pool, handles, children = self.pool(2, max_compute=1)
        await pool.start()
        first, second = pool.lane(), pool.lane()                 # pinned to different children
        for child in children.values():
            child.delay = 0.03
        await asyncio.gather(first.readout("ab", LETTERS), second.readout("cd", LETTERS))
        self.assertEqual(children[18081].flight["max"], 1, "one permit serializes both children")

    async def test_cancelled_call_releases_permit_without_judging(self):
        pool, handles, children = self.pool(2, max_compute=1)
        await pool.start()
        lane = pool.lane()                                       # child 0
        child = children[18081]
        child.delay = 5.0
        child.residue = 0.5                                      # the child keeps computing briefly after the disconnect
        task = asyncio.create_task(lane.readout("ab", LETTERS))
        for _ in range(200):
            if child.flight["now"] > 0:
                break
            await asyncio.sleep(0.001)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(pool.status()["processes"][0]["suspect"],
                         "a cancel is the caller giving up, not the child failing")
        self.assertEqual(pool.status()["live"], 2)
        self.assertEqual(pool.lane_moves, 0)
        self.assertEqual(child.flight["now"], 1, "the fake child still holds its cancelled flight")
        self.assertEqual(pool.lane().backend.url, "http://127.0.0.1:18082", "cancellation must not cool the lane")
        child.delay = 0.0
        started = asyncio.get_running_loop().time()
        await lane.readout("cd", LETTERS)                        # lock and permit were returned at cancel time
        elapsed = asyncio.get_running_loop().time() - started
        self.assertLess(elapsed, child.residue, "the pool must not wait out the upstream stop residue")
        self.assertEqual(pool.lane_moves, 0)

    async def test_cancel_while_waiting_for_lane_lock_is_clean(self):
        pool, handles, children = self.pool(1)
        await pool.start()
        first, second = pool.lane(), pool.lane()
        children[18081].delay = 0.3
        running = asyncio.create_task(first.readout("ab", LETTERS))
        for _ in range(200):
            if children[18081].flight["now"] > 0:
                break
            await asyncio.sleep(0.001)
        waiting = asyncio.create_task(second.readout("cd", LETTERS))
        await asyncio.sleep(0.02)                                # let it block on the lane lock
        waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting
        self.assertEqual(len(await running), 2)
        children[18081].delay = 0.0
        self.assertEqual(len(await second.readout("ef", LETTERS)), 2, "the lane lock was released")
        self.assertFalse(pool.status()["processes"][0]["suspect"])
        self.assertEqual(pool.lane_moves, 0)

    async def test_cancel_while_waiting_for_gpu_permit_is_clean(self):
        pool, handles, children = self.pool(2, max_compute=1)
        await pool.start()
        holder, waiter = pool.lane(), pool.lane()                # child 0 holds the only permit, child 1 queues
        children[18081].delay = 0.3
        holding = asyncio.create_task(holder.readout("ab", LETTERS))
        for _ in range(200):
            if children[18081].flight["now"] > 0:
                break
            await asyncio.sleep(0.001)
        blocked = asyncio.create_task(waiter.readout("cd", LETTERS))
        await asyncio.sleep(0.02)                                # let it block on _take(slots)
        blocked.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await blocked
        self.assertFalse(pool._lanes[1].lock.locked(), "the cancelled waiter released its lane lock")
        self.assertEqual(len(await holding), 2)
        self.assertEqual(len(await waiter.readout("ef", LETTERS)), 2, "the GPU permit was not leaked")
        self.assertFalse(pool.status()["processes"][1]["suspect"])
        self.assertEqual(pool.lane_moves, 0)

    async def test_take_hands_a_cancelled_waiters_slot_on(self):
        """A waiter cancelled *while the permit is still held* is popped cleanly on the 3.9 floor, not a lost wakeup.

        This pins the orphan-keeps-waiting-and-hands-back path: the waiter's ``acquire`` task is left to finish and
        the permit it eventually gets is returned to the semaphore, so a later ``_take`` still sees a free slot. It
        does *not* cover the gh-90155 loss window; see ``test_take_survives_a_cancel_after_the_wakeup`` for that.
        """
        sem = asyncio.Semaphore(1)
        await _take(sem)                                     # hold the only permit
        waiter = asyncio.ensure_future(_take(sem))
        await asyncio.sleep(0)                               # let the waiter queue its acquire
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        sem.release()                                        # the slot the cancelled waiter would have swallowed
        await asyncio.wait_for(_take(sem), 1)                # the handed-back permit is still there; fail, do not hang

    async def test_take_survives_a_cancel_after_the_wakeup(self):
        """gh-90155: a cancel landing *after* the wakeup is delivered must not swallow the slot.

        The waiter queues, ``release()`` hands it the wakeup, and only then is it cancelled — with no await between
        the two, so the grant is pending but the waiter has not been resumed. A bare ``await primitive.acquire()``
        loses that wakeup on the Python 3.9 floor and wedges the semaphore; ``_take`` must hand the slot back.
        """
        sem = asyncio.Semaphore(1)
        await _take(sem)                                     # hold the only permit
        waiter = asyncio.ensure_future(_take(sem))
        await asyncio.sleep(0)                               # let the waiter queue its acquire
        sem.release()                                        # deliver the wakeup...
        waiter.cancel()                                      # ...then cancel before the waiter is resumed
        await asyncio.gather(waiter, return_exceptions=True)
        self.assertTrue(waiter.cancelled())
        await asyncio.wait_for(_take(sem), 1)                # a lost wakeup wedges here; fail in a second, do not hang

    async def test_transport_backstop_matches_compute_budget(self):
        pool, handles, children = self.pool(1)
        await pool.start()
        # No public accessor for a lane's built backend; the convention allows a private touch where none exists.
        self.assertEqual(pool._lanes[0].backend.timeout, pool.config.request_timeout_s + TRANSPORT_GRACE)

    async def test_compute_timeout_marks_suspect_and_moves(self):
        pool, handles, children = self.pool(2, request_timeout_s=0.05)
        await pool.start()
        lane = pool.lane()                                       # child 0
        children[18081].delay = 0.5                              # slower than the compute budget
        result = await lane.readout("ab", LETTERS)
        self.assertEqual(len(result), 2)
        self.assertEqual(pool.lane_moves, 1)
        self.assertTrue(pool.status()["processes"][0]["suspect"])
        self.assertEqual(pool.status()["live"], 1)

    def test_pool_constructed_outside_a_loop_is_usable(self):
        # Regression guard for Python 3.9: a Semaphore built in __init__ binds get_event_loop()'s loop, not the one
        # start()/asyncio.run later uses. Construct here (no running loop), then drive everything in a fresh loop.
        pool, handles, children, runner = make_pool(2, max_compute=1)
        for child in children.values():
            child.delay = 0.02

        async def drive():
            await pool.start()
            try:
                first, second = pool.lane(), pool.lane()
                return await asyncio.gather(first.readout("ab", LETTERS), second.readout("cd", LETTERS))
            finally:
                await pool.close()

        results = asyncio.run(drive())
        self.assertEqual([len(result) for result in results], [2, 2])
        self.assertEqual(children[18081].flight["max"], 1)


# ----------------------------------------------------------------------------- S4: runner
class _ServerState:
    """What a fake llama-server answers: readiness props, a wedge switch and the calls it has seen."""

    def __init__(self, ctx, vision=True, marker="<__media__>", whole=True, n_ctx=None):
        self.ctx = ctx
        self.vision = vision
        self.marker = marker
        self.whole = whole
        self.n_ctx = ctx if n_ctx is None else n_ctx
        self.health = 200
        self.wedged = False
        self.release = threading.Event()
        self.calls = []
        self.lock = threading.Lock()

    def completions(self):
        with self.lock:
            return [body for path, body in self.calls if path.startswith("/completion")]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state = None

    def log_message(self, *args):
        pass

    def _reply(self, status, payload):
        data = json.dumps(payload).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        state = self.state
        if self.path.startswith("/health"):
            if state.health != 200:
                return self._reply(state.health, {"status": "loading model"})
            return self._reply(200, {"status": "ok"})
        if self.path.startswith("/props"):
            return self._reply(200, {"default_generation_settings": {"n_ctx": state.n_ctx},
                                     "modalities": {"vision": state.vision},
                                     "media_marker": state.marker,
                                     "mtmd_prompt_whole_when_non_causal": state.whole})
        self._reply(404, {"error": "not found"})

    def do_POST(self):
        state = self.state
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        with state.lock:
            state.calls.append((self.path, body))
        if state.wedged:
            state.release.wait(30)                       # a wedged slot: accepts, never answers
            return
        if self.path.startswith("/completion"):
            ids = [t for t, _ in (body.get("logit_bias") or [])] or LETTERS
            probs = [{"id": t, "token": "x", "prob": 1.0 / len(ids)} for t in ids]
            return self._reply(200, {"content": "A", "completion_probabilities": [{"id": ids[0], "top_probs": probs}]})
        self._reply(404, {"error": "not found"})


class FakeLlama:
    """A tiny llama-server on one thread: /health, /props and /completion, a wedge switch and a stop."""

    def __init__(self, port, ctx, **state):
        self.state = _ServerState(ctx, **state)
        handler = type("Handler", (_Handler,), {"state": self.state})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
        self.httpd.daemon_threads = True
        self.port = port
        self.rc = None
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()

    def stop(self):
        if self.rc is None:
            self.rc = -15
            self.state.release.set()
            self.httpd.shutdown()
            self.httpd.server_close()


class FakeProc:
    """The process surface the runner uses; a server-backed one or an immediately exited one."""

    def __init__(self, server, pid, rc=None):
        self.server = server
        self.pid = pid
        self.rc = rc

    def poll(self):
        if self.server is not None and self.server.rc is not None:
            return self.server.rc
        return self.rc

    def send_signal(self, sig):
        if self.server is not None and sig in (signal.SIGINT, signal.SIGTERM):
            self.server.stop()

    def terminate(self):
        self.send_signal(signal.SIGTERM)

    def kill(self):
        if self.server is not None:
            self.server.stop()
        self.rc = -9

    def wait(self, timeout=None):
        if self.poll() is None:
            self.send_signal(signal.SIGTERM)
        return self.poll()


class Spawner:
    """The runner's `spawn` seam: bind a fake server on the argv's port, or emulate a crash loop."""

    def __init__(self, ctx=CTX, **state):
        self.ctx = ctx
        self.state = state
        self.servers = {}
        self.envs = {}
        self.argvs = []
        self.crash_loop = False

    def __call__(self, argv, env, log_path):
        port = int(argv[argv.index("--port") + 1])
        self.argvs.append((port, list(argv)))
        self.envs[port] = dict(env)
        if self.crash_loop:
            return FakeProc(None, 40000 + port, rc=1)
        server = FakeLlama(port, self.ctx, **self.state)
        self.servers[port] = server
        return FakeProc(server, 40000 + port)

    def stop_all(self):
        for server in self.servers.values():
            server.stop()


def urllib_transport(url, timeout):
    """A lane transport over real HTTP with the runner's stdlib helper, mapping transport errors to BackendError."""

    async def transport(full_url, body):
        try:
            return await asyncio.to_thread(http_json, full_url, body, timeout)
        except (OSError, urllib.error.URLError, ValueError) as e:
            raise BackendError(f"{full_url}: {e}") from None

    return transport


class RunnerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.cleanups = []

    async def asyncTearDown(self):
        for cleanup in reversed(self.cleanups):
            await cleanup()

    def runner(self, count=1, **over):
        base = free_run(count + 1)
        values = dict(base_port=base, max_procs=count, ready_timeout_s=2.0, request_timeout_s=0.5,
                      probe_interval_s=0.0, backoff_s=(0.01, 0.01, 0.01), vram_reserve_mb=0)
        values.update(over)
        state = values.pop("state", {})
        cfg = config(**values)
        spawner = Spawner(CTX, **state)
        runner = Runner(cfg, spawn=spawner, free_mb=lambda: 100000, vram_of=lambda pid: 500, tick_s=0.02)
        self.cleanups.append(lambda: asyncio.to_thread(spawner.stop_all))
        self.cleanups.append(runner.stop)                      # runs first: nothing is left to notice the kill
        return runner, spawner, base

    async def test_slice10_two_fake_servers_live(self):
        runner, spawner, base = self.runner(count=2)
        await runner.start()
        status = runner.status()
        self.assertEqual((status["size"], status["live"], status["growth_stopped"]), (2, 2, None))
        self.assertEqual([entry["port"] for entry in status["processes"]], [base, base + 1])
        self.assertEqual([entry["state"] for entry in status["processes"]], ["live", "live"])
        self.assertEqual([entry["restarts"] for entry in status["processes"]], [0, 0])
        self.assertEqual(status["quant"], "Q8_0")
        self.assertEqual(status["ctx"], CTX)
        port, argv = spawner.argvs[0]
        self.assertEqual(port, base)
        self.assertEqual(argv, child_argv(runner.config, port))
        self.assertEqual(spawner.envs[port]["STARTLUX_LLAMACPP_BIDIR"], "server")

    async def test_slice11_health_without_props_gate_is_a_failed_start(self):
        runner, spawner, base = self.runner(state={"vision": False})
        with self.assertRaises(StartFailed) as raised:
            await runner.start()
        self.assertEqual(raised.exception.index, 0)
        self.assertEqual(raised.exception.reason, "start failed")
        self.assertIn("vision", str(raised.exception))
        self.assertEqual(runner.handles(), ())                 # nothing half-started is kept
        self.assertIsNotNone(spawner.servers[base].rc)         # and the child was killed

        runner, spawner, base = self.runner(state={"n_ctx": 2048})
        with self.assertRaises(StartFailed) as raised:
            await runner.start()
        self.assertIn("n_ctx", str(raised.exception))

    async def test_slice12_kill_child_restart_and_move(self):
        runner, spawner, base = self.runner(count=2)
        cfg = runner.config
        pool = LlamaCppPool(cfg, FakeTokenizer(), runner=runner,
                            transport_factory=lambda url: urllib_transport(url, cfg.request_timeout_s))
        self.cleanups.append(pool.close)
        await pool.start()
        lane = pool.lane()
        killed = spawner.servers[base]
        killed.stop()                                          # kill -9 in spirit
        await lane.readout("ab", LETTERS)                      # the question moves, it does not fail
        self.assertEqual(pool.lane_moves, 1)
        self.assertEqual(len(killed.state.completions()), 0)   # the dead child was skipped, not called
        self.assertEqual(len(spawner.servers[base + 1].state.completions()), 1)

        def restarted():
            entry = {p["port"]: p for p in runner.status()["processes"]}[base]
            return entry if entry["restarts"] >= 1 and entry["state"] == "live" else None

        entry = await self.wait_for(restarted)
        self.assertEqual(entry["state"], "live")
        self.assertEqual(entry["restarts"], 1)

    async def test_slice13_wedged_child_excluded_and_readmitted(self):
        runner, spawner, base = self.runner(count=2, request_timeout_s=0.3, probe_interval_s=0.01)
        cfg = runner.config
        pool = LlamaCppPool(cfg, FakeTokenizer(), runner=runner,
                            transport_factory=lambda url: urllib_transport(url, cfg.request_timeout_s))
        self.cleanups.append(pool.close)
        await pool.start()
        lane = pool.lane()
        wedged = spawner.servers[base]
        wedged.state.wedged = True
        result = await lane.readout("ab", LETTERS)              # the call times out and moves: it does not fail
        self.assertEqual(len(result), 2)
        self.assertEqual(pool.lane_moves, 1)
        lane_calls = [body for body in wedged.state.completions() if not isinstance(body.get("prompt"), str)]
        self.assertEqual(len(lane_calls), 1, "the wedged child is tried exactly once")
        self.assertEqual(pool.lane().backend.url, f"http://127.0.0.1:{base + 1}")
        self.assertEqual(wedged.state.health, 200)                  # a wedge still answers /health

        wedged.state.wedged = False
        wedged.state.release.set()                             # the slot frees, the probe can pass

        async def readmitted():
            for _ in range(200):
                if pool.lane().backend.url == f"http://127.0.0.1:{base}":
                    return True
                await asyncio.sleep(0.02)
            return False

        self.assertTrue(await readmitted(), "a passing probe must put the child back into the live set")

    async def test_slice14_three_failures_then_failed(self):
        runner, spawner, base = self.runner(count=1)
        await runner.start()
        spawner.crash_loop = True
        spawner.servers[base].stop()

        entry = await self.wait_for(lambda: {p["port"]: p for p in runner.status()["processes"]}[base]
                                    if {p["port"]: p for p in runner.status()["processes"]}[base]["state"] == "failed"
                                    else None)
        self.assertEqual(entry["restarts"], 3)
        self.assertEqual(entry["uptime_s"], 0)
        self.assertEqual(len([port for port, _ in spawner.argvs if port == base]), 4)   # start + 3 attempts, no 4th
        await asyncio.sleep(0.1)
        self.assertEqual(len([port for port, _ in spawner.argvs if port == base]), 4)

    def test_child_log_is_appended_not_truncated(self):
        """A restart appends to the same file: the crashed run's last lines survive for the §6 failure report."""
        workdir = tempfile.mkdtemp(prefix="llamacpp_pool_append_")
        self.addCleanup(shutil.rmtree, workdir, True)
        port = free_run(1)
        log_path = os.path.join(workdir, f"llama_0_{port}.log")
        for marker in ("marker-one", "marker-two"):
            argv = [sys.executable, "-c", f"print('{marker}')", "--port", str(port)]
            proc = Runner._spawn_process(argv, dict(os.environ), log_path)
            self.assertEqual(proc.wait(timeout=30), 0)

        with open(log_path) as f:
            text = f.read()
        headers = [line for line in text.splitlines() if line.startswith("=== ")]
        self.assertEqual(len(headers), 2, f"one header per start, got:\n{text}")
        for header in headers:
            self.assertIn(f"index=0 port={port}", header)
            self.assertIn("argv=", header)
        self.assertEqual(len([line for line in text.splitlines() if line.startswith("pid=")]), 2)
        self.assertIn("marker-one", text)                      # the first run was not truncated by the second
        self.assertIn("marker-two", text)
        self.assertLess(text.index(headers[0]), text.index("marker-one"))
        self.assertLess(text.index(headers[1]), text.index("marker-two"))

    async def wait_for(self, probe, timeout=5.0):
        """Poll a probe (None means "not yet") without a fixed iteration count."""
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            value = probe()
            if value is not None:
                return value
            await asyncio.sleep(0.02)
        self.fail("condition not reached")


# ----------------------------------------------------------------------------- S5: status
class StatusTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.cleanups = []

    async def asyncTearDown(self):
        for cleanup in reversed(self.cleanups):
            await cleanup()

    async def test_slice15_status_semantics_after_kill(self):
        base = free_run(3)
        cfg = config(base_port=base, max_procs=2, ready_timeout_s=2.0, request_timeout_s=0.5,
                     backoff_s=(0.01, 0.01, 0.01))
        spawner = Spawner(CTX)
        runner = Runner(cfg, spawn=spawner, free_mb=lambda: 100000, vram_of=lambda pid: 500, tick_s=0.02)
        pool = LlamaCppPool(cfg, FakeTokenizer(), runner=runner,
                            transport_factory=lambda url: urllib_transport(url, cfg.request_timeout_s))
        self.cleanups.append(lambda: asyncio.to_thread(spawner.stop_all))
        self.cleanups.append(pool.close)                       # runs first, cancelling the supervisor
        await pool.start()
        lane = pool.lane()
        spawner.servers[base].stop()
        await lane.readout("ab", LETTERS)

        status = pool.status()
        self.assertEqual((status["quant"], status["ctx"], status["size"], status["lane_moves"]),
                         ("Q8_0", CTX, 2, 1))
        self.assertEqual(set(status), {"quant", "ctx", "size", "live", "growth_stopped", "vram_free_mb",
                                       "lane_moves", "max_compute", "processes"})
        for entry in status["processes"]:
            self.assertEqual(set(entry), {"port", "pid", "state", "suspect", "restarts", "uptime_s"})
            self.assertIn(entry["state"], ("live", "restarting", "failed"))
        self.assertEqual(sum(1 for e in status["processes"] if e["state"] == "live" and not e["suspect"]),
                         status["live"])

        deadline = asyncio.get_running_loop().time() + 5.0
        while asyncio.get_running_loop().time() < deadline:
            status = pool.status()
            killed = {entry["port"]: entry for entry in status["processes"]}[base]
            if killed["restarts"] >= 1 and killed["state"] == "live":
                break
            await asyncio.sleep(0.02)
        self.assertEqual(status["live"], 2)

        # growth_stopped surfaces the recorded reason: a card that cannot hold a second child
        cfg = config(base_port=free_run(2), ready_timeout_s=2.0)
        spawner = Spawner(CTX)
        runner = Runner(cfg, spawn=spawner, free_mb=lambda: 100, vram_of=lambda pid: 500, tick_s=0.02)
        self.cleanups.append(lambda: asyncio.to_thread(spawner.stop_all))
        self.cleanups.append(runner.stop)
        await runner.start()
        status = runner.status()
        self.assertEqual((status["size"], status["growth_stopped"], status["live"]), (1, "vram", 1))

    async def test_suspect_child_leaves_live_but_keeps_state(self):
        base = free_run(3)
        cfg = config(base_port=base, max_procs=2, ready_timeout_s=2.0, probe_interval_s=0.0)
        spawner = Spawner(CTX)
        runner = Runner(cfg, spawn=spawner, free_mb=lambda: 100000, vram_of=lambda pid: 500, tick_s=0.02)
        self.cleanups.append(lambda: asyncio.to_thread(spawner.stop_all))
        self.cleanups.append(runner.stop)                      # runs first, cancelling the supervisor
        await runner.start()
        status = runner.status()
        self.assertEqual((status["size"], status["live"]), (2, 2))
        self.assertEqual([entry["suspect"] for entry in status["processes"]], [False, False])

        runner.handles()[0].suspect = True                     # what a failed lane call leaves behind (§3)
        status = runner.status()
        self.assertEqual((status["size"], status["live"]), (2, 1))
        entry = {p["port"]: p for p in status["processes"]}[base]
        self.assertEqual((entry["state"], entry["suspect"]), ("live", True))

    def test_status_is_pure_over_its_object(self):
        class Child:
            port, pid, state, restarts = 18081, 4242, "failed", 3

            @property
            def uptime_s(self):
                return 0

        class Pool:
            config = config()
            children = (Child(),)
            lane_moves = 2
            growth_stopped = "vram"

            def vram_free_mb(self):
                return 812

        self.assertEqual(pool_status(Pool()), {"quant": "Q8_0", "ctx": CTX, "size": 1, "live": 0,
                                               "growth_stopped": "vram", "vram_free_mb": 812, "lane_moves": 2,
                                               "max_compute": 2,
                                               "processes": [{"port": 18081, "pid": 4242, "state": "failed",
                                                              "suspect": False,
                                                              "restarts": 3, "uptime_s": 0}]})


if __name__ == "__main__":
    unittest.main()
