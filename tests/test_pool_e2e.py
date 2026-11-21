"""End-to-end evidence for the llama.cpp pool: the real ``Runner`` spawns real child processes, the real
``LlamaCppPool`` reads them out over HTTP, and the real server answers ``/v1/systemone`` and ``/pool/status``.

The acceptance run of docs/llamacpp_pool.md §11 needs the patched CUDA build and the GGUFs, which this machine does
not have. This test is the closest end-to-end evidence available: each child is a small executable Python script that
speaks the four responses the composition actually depends on — ``/health``, ``/props`` (the readiness gate of §6:
vision, ``n_ctx`` equal to ``--ctx-size``, a media marker, patch 0003), ``/completion`` in the shape
``backends/llamacpp.py`` parses for a text read-out, and a clean exit on SIGINT/SIGTERM. Nothing else is faked: the
argv, ports, readiness probing, growth, lane pick, move chain, ``/pool/status`` and the decision route are the real
code paths, and the process boundary is a real one. No model, no GPU, no network beyond localhost.

The children get the whole argv of §6 (``plan.child_argv``) and ignore every flag but ``--port``/``--ctx-size``,
which is itself part of what this test pins: an executable that only understands the two flags the fake needs must
still start, so an extra flag added to ``child_argv`` does not break the harness silently — it simply is not read.

Two seams are injected, both documented test seams of ``Runner``: ``free_mb``/``vram_of`` stand in for
``nvidia-smi`` (there is no GPU), and the tick stays at its production one second. The spawn seam is *not* injected:
``Runner._spawn_process`` runs the script as a real subprocess, log redirection and all.

One subtlety in the kill test, worth stating because it looks like an ordering mistake: the pool's ``lane()`` checks
``alive()`` before handing out a child, so a child that has already exited is skipped and no call ever fails on it.
The move chain is observable only in the window the design is written for — the process is still running but its
listener has gone (it answered SIGTERM by closing the socket, and exits a couple of seconds later). The request is
sent inside that window; the exit and the ``restarting`` state are polled for afterwards.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal
import socket
import sys
import tempfile
import textwrap
import time
import unittest
from dataclasses import replace

from startlux_decide.backends.fake import FakeTokenizer
from startlux_decide.llamacpp_pool import LlamaCppPool
from startlux_decide.llamacpp_pool.config import load_config, read_env_file
from startlux_decide.llamacpp_pool.runner import Runner
from startlux_decide.modelcfg import load_model_folder

from .folders import make_folder
from .test_pipeline import QUESTIONS

try:
    from aiohttp.test_utils import TestClient, TestServer

    from startlux_decide.server import create_app
except ImportError:                       # the pure-logic suite runs without aiohttp
    TestClient = None

# The runner logs restarts and failed starts at WARNING/ERROR; the kill test drives that path on purpose.
logging.getLogger("startlux_decide.llamacpp_pool").setLevel(logging.CRITICAL)

CTX = 1024

# The fake child's source. Only the shebang is substituted; everything else comes from argv or from its own path,
# and the port is also how the parent tells which child answered.
CHILD_SOURCE = '''\
#!{python}
"""A fake llama-server: /health, /props, /completion and a clean SIGINT/SIGTERM exit."""

import json
import math
import os
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))


def flag(name):
    return sys.argv[sys.argv.index(name) + 1]


PORT = int(flag("--port"))
CTX = int(flag("--ctx-size"))
CALLS = os.path.join(HERE, "calls_%d.jsonl" % PORT)
LOCK = threading.Lock()
CONNS = set()                                       # accepted sockets: a drained child closes those too


def answer(body):
    """The read-out shape backends/llamacpp.py parses: one completion_probabilities row whose top_probs cover
    exactly the requested letter ids (the logit_bias of the request)."""
    ids = [int(pair[0]) for pair in (body.get("logit_bias") or [])] or [65, 66]
    if PORT % 2:                                    # odd port: the last letter wins; even port: the first
        weights = [1.0] * (len(ids) - 1) + [3.0]
    else:
        weights = [3.0] + [1.0] * (len(ids) - 1)
    total = sum(weights)
    probs = [{"id": t, "token": chr(t), "prob": w / total} for t, w in zip(ids, weights)]
    return {"content": "", "tokens_predicted": 1, "tokens_evaluated": 1, "stop_type": "limit",
            "completion_probabilities": [{"id": ids[0], "token": chr(ids[0]), "top_probs": probs,
                                          "top_logprobs": [{"id": p["id"], "logprob": math.log(p["prob"])}
                                                           for p in probs]}]}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        with LOCK:
            CONNS.add(self.connection)

    def finish(self):
        with LOCK:
            CONNS.discard(self.connection)
        super().finish()

    def reply(self, status, payload):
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
        path = self.path.split("?")[0]
        if path.endswith("/health"):
            return self.reply(200, {"status": "ok"})
        if path.endswith("/props"):
            return self.reply(200, {"default_generation_settings": {"n_ctx": CTX},
                                    "modalities": {"vision": True},
                                    "media_marker": "<__test_media__>",
                                    "mtmd_prompt_whole_when_non_causal": True})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if not self.path.split("?")[0].endswith("/completion"):
            return self.reply(404, {"error": "not found"})
        with LOCK:
            with open(CALLS, "a") as f:
                f.write("%d\\n" % PORT)              # one line per read-out: the parent counts children by it
        self.reply(200, answer(body))


httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
httpd.daemon_threads = True


def drain(_signum=None, _frame=None):
    """SIGINT/SIGTERM: stop listening at once, but exit only after a short grace.

    The gap is what lets the pool's move chain be observed: the process is alive (so lane() still hands it out) while
    its port already refuses connections (so the call fails with a BackendError, exactly like a child that died
    between two requests). Closing the listener is done from a second thread because shutdown() waits for
    serve_forever to return.
    """
    def close():
        httpd.shutdown()
        httpd.server_close()
        with LOCK:                                  # keep-alive connections the lanes already hold must die too,
            conns = list(CONNS)                     # or the read-out would be answered over the open socket
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        open(os.path.join(HERE, "drained_%d" % PORT), "w").close()   # the parent waits on this marker
        time.sleep(2.0)
        os._exit(0)
    threading.Thread(target=close, daemon=True).start()


signal.signal(signal.SIGINT, drain)
signal.signal(signal.SIGTERM, drain)
httpd.serve_forever(poll_interval=0.02)
time.sleep(5.0)                                      # the watcher thread exits the process; this is a floor
'''


def free_ports(count: int) -> int:
    """A base port with `count` consecutive free ports (the runner binds base_port + index)."""
    for base in range(20000, 60000, 7):
        held = []
        try:
            for port in range(base, base + count):
                sock = socket.socket()
                held.append(sock)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
            return base
        except OSError:
            continue
        finally:
            for sock in held:
                sock.close()
    raise RuntimeError("no run of free ports")


class _StartedPool:
    """The pool already started by the test, handed to ``create_app`` without a second start.

    ``create_app``'s ``on_startup`` calls ``backend.start()``; starting an already running pool would grow a second
    set of children. Every other attribute (``tokenizer``, ``lane``, ``describe``, ``close`` …) is the real pool's.
    """

    def __init__(self, pool: LlamaCppPool):
        self._pool = pool

    def __getattr__(self, name):
        return getattr(self._pool, name)

    async def start(self) -> None:
        return None


@unittest.skipUnless(TestClient is not None, "needs aiohttp")
class PoolEndToEndTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.dir = tempfile.mkdtemp(prefix="pool_e2e_")
        self.folder = make_folder("instant")
        script = os.path.join(self.dir, "fake_llama_server.py")
        with open(script, "w") as f:
            f.write(CHILD_SOURCE.replace("{python}", sys.executable))
        os.chmod(script, 0o755)
        self.base_port = free_ports(2)
        env_path = os.path.join(self.dir, "pool.env")
        with open(env_path, "w") as f:
            f.write(textwrap.dedent(f"""\
                BACKEND=llamacpp-pool
                MODEL_DIR={self.folder}
                LLAMACPP_BIN={script}
                LLAMACPP_GGUF={self.dir}/model-Q8_0.gguf
                LLAMACPP_MMPROJ={self.dir}/mmproj-F16.gguf
                LLAMACPP_QUANT=Q8_0
                LLAMACPP_CTX={CTX}
                LLAMACPP_BATCH={CTX}
                LLAMACPP_BASE_PORT={self.base_port}
                LLAMACPP_MAX_PROCS=2
                LLAMACPP_VRAM_RESERVE_MB=0
                LLAMACPP_READY_TIMEOUT_S=10
                LLAMACPP_REQUEST_TIMEOUT_S=5
                LLAMACPP_SERVE_TIMEOUT_S=20
                LLAMACPP_ATTEMPTS=1
                LLAMACPP_RESTART_LIMIT=3
                LLAMACPP_BACKOFF_S=5
                LLAMACPP_PROBE_INTERVAL_S=15
                LLAMACPP_LOG_DIR={self.dir}/logs
                STARTLUX_LLAMACPP_BIDIR=server
                """))
        self.config = load_config(read_env_file(env_path))
        # free_mb/vram_of are the runner's documented nvidia-smi seams; this machine has no GPU. Spawn and probing
        # are the real ones.
        self.pool = LlamaCppPool(self.config, FakeTokenizer(),
                                 runner=Runner(self.config, free_mb=lambda: 100000, vram_of=lambda pid: 500))
        await self.pool.start()
        self.app = create_app(load_model_folder(self.folder), _StartedPool(self.pool), "test-model",
                              pool_status=self.pool.status)
        self.server = TestServer(self.app)
        await self.server.start_server(access_log=None)
        self.client = TestClient(self.server)

    async def asyncTearDown(self):
        await self.client.close()                       # app cleanup calls pool.close() (idempotent)
        await self.pool.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    # ------------------------------------------------------------------ helpers
    def calls(self, port: int) -> int:
        """The read-outs this child answered (the fake appends one line per /completion)."""
        try:
            with open(os.path.join(self.dir, "calls_%d.jsonl" % port)) as f:
                return sum(1 for line in f if line.strip())
        except FileNotFoundError:
            return 0

    async def status(self) -> dict:
        response = await self.client.get("/pool/status")
        self.assertEqual(response.status, 200)
        return await response.json()

    async def wait_for(self, predicate, timeout: float = 5.0) -> dict:
        """Poll GET /pool/status until `predicate` accepts it (no fixed sleeps); return the last document."""
        deadline = time.monotonic() + timeout
        while True:
            document = await self.status()
            if predicate(document):
                return document
            if time.monotonic() > deadline:
                self.fail(f"/pool/status did not reach the expected state in {timeout:g} s: {document}")
            await asyncio.sleep(0.02)

    # ------------------------------------------------------------------ tests
    async def test_pool_status_through_the_real_server(self):
        document = await self.status()
        self.assertEqual(document["size"], 2)
        self.assertEqual(document["live"], 2)
        self.assertIsNone(document["growth_stopped"])
        self.assertEqual(document["quant"], "Q8_0")
        self.assertEqual(document["ctx"], CTX)
        ports = [entry["port"] for entry in document["processes"]]
        self.assertEqual(ports, [self.base_port, self.base_port + 1])
        self.assertTrue(all(entry["pid"] > 0 for entry in document["processes"]))
        self.assertEqual([entry["state"] for entry in document["processes"]], ["live", "live"])

    async def test_decision_route_fans_out_over_the_children(self):
        response = await self.client.post("/v1/systemone", json={"state": "charged twice", "questions": QUESTIONS})
        self.assertEqual(response.status, 200)
        out = await response.json()
        self.assertEqual(out["model"], "test-model")
        self.assertEqual(list(out["answers"]), ["team", "urgent", "severity"])
        self.assertEqual(set(out["answers"]["team"]), {"type", "choice", "confidence", "probabilities"})
        self.assertEqual(set(out["answers"]["urgent"]), {"type", "noul"})
        self.assertEqual(set(out["answers"]["severity"]),
                         {"type", "score", "confidence", "legend", "probabilities"})
        # lane() is round robin over questions, so three questions in one request reach both children.
        deadline = time.monotonic() + 5.0
        while self.calls(self.base_port) < 1 or self.calls(self.base_port + 1) < 1:
            self.assertLessEqual(time.monotonic(), deadline, "one child never answered a read-out")
            await asyncio.sleep(0.02)

    async def test_a_missing_binary_is_a_clean_system_exit(self):
        """docs/llamacpp_pool.md §8: the first child's failure is a clean start error (exit code 1, no traceback).

        The pool converts ``Runner.start()``'s ``StartFailed`` into ``SystemExit``; the CLI's main() prints that
        message without a traceback. The runner's own contract is unchanged (its S4 tests still expect
        ``StartFailed``), and nothing is left running or half-started here.
        """
        missing = os.path.join(self.dir, "no-such-llama-server")
        log_dir = os.path.join(self.dir, "failed-logs")
        config = replace(self.config, binary=missing, base_port=free_ports(1), log_dir=log_dir)
        pool = LlamaCppPool(config, FakeTokenizer(),
                            runner=Runner(config, free_mb=lambda: 100000, vram_of=lambda pid: 500))
        try:
            with self.assertRaises(SystemExit) as raised:
                await pool.start()
            self.assertIn("the pool could not start", str(raised.exception))
            self.assertIn(missing, str(raised.exception))
            self.assertIn("process 0 failed to start", str(raised.exception))
            # Nothing is left behind: no child, no lane, no context. The log records the attempt and its argv (the
            # runner writes its start header before Popen), but no process ever existed, so no pid line follows.
            self.assertEqual(pool.children, ())
            self.assertEqual(pool.runner.handles(), ())
            self.assertEqual(pool.context_length, None)
            self.assertEqual(os.listdir(log_dir), ["llama_0_%d.log" % config.base_port])
            with open(os.path.join(log_dir, "llama_0_%d.log" % config.base_port)) as f:
                attempt = f.read()
            self.assertIn(missing, attempt)             # the attempted argv is on record
            self.assertEqual(attempt.count("=== "), 1)  # exactly one start, no restart loop
            self.assertNotIn("pid=", attempt)           # and no process was ever created
            await pool.close()                          # idempotent, and proves the failed pool can be closed
        finally:
            shutil.rmtree(log_dir, ignore_errors=True)

    async def test_a_child_dies_and_the_question_moves(self):
        before = await self.status()
        victim = before["processes"][1]
        self.assertEqual(victim["state"], "live")
        os.kill(victim["pid"], signal.SIGTERM)
        # The fake answers SIGTERM by closing its listener and its keep-alive connections, writing this marker and
        # only then exiting (2 s later). Waiting on the marker puts the request in exactly that gap: the process is
        # still running, so lane() still hands it out, but the call fails — the move chain of §3.
        marker = os.path.join(self.dir, "drained_%d" % victim["port"])
        deadline = time.monotonic() + 5.0
        while not os.path.exists(marker):
            self.assertLessEqual(time.monotonic(), deadline, "the killed child did not drain")
            await asyncio.sleep(0.02)
        self.assertIsNone(self.pool.children[1].proc.poll())     # still alive while the call is made

        response = await self.client.post("/v1/systemone", json={"state": "charged twice", "questions": QUESTIONS})
        self.assertEqual(response.status, 200)
        self.assertGreaterEqual(self.pool.lane_moves, 1)

        # The process exits after its grace period; the supervisor notices within its one-second tick and the child
        # leaves the live set (it stays "restarting" while the configured 5 s backoff runs).
        document = await self.wait_for(lambda d: d["processes"][1]["state"] != "live")
        self.assertEqual(document["processes"][0]["state"], "live")
        self.assertLess(document["live"], 2)


if __name__ == "__main__":
    unittest.main()
