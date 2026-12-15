"""The llama.cpp pool's two hooks in the existing server (docs/llamacpp_pool.md §4 touch point 3, §9): the read-only
GET /pool/status that is open without keys and 401 with them, and the decide_timeout that answers 504 with
Retry-After while still writing the access and request logs. Needs aiohttp."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import socket
import tempfile
import time
import unittest

from startlux_decide.backends.fake import FakeBackend
from startlux_decide.modelcfg import load_model_folder
from startlux_decide.serving import AccessLog, ApiKeys, RequestLog, ServeOptions

from .folders import make_folder
from .test_pipeline import QUESTIONS, closing
from .test_serving_files import KEY_A, replace_file

try:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from startlux_decide.server import INFLIGHT, create_app
except ImportError:                       # the pure-logic suite runs without aiohttp
    TestClient = None

STATUS = {"quant": "Q8_0", "ctx": 16384, "size": 2, "live": 2, "processes": [{"port": 18081, "state": "live"}]}
BODY = {"state": "charged twice", "questions": QUESTIONS}
ACCESS_FIELDS = {"time", "request_id", "method", "route", "status", "total_ms", "client_ip", "key_id", "questions",
                 "input_tokens", "thought_tokens", "wall_ms", "first_pass_sum_ms", "thought_span_ms",
                 "after_thought_sum_ms"}
REQUEST_FIELDS = {"time", "request_id", "route", "status", "total_ms", "client", "key_id", "body_bytes", "request",
                  "response"}


@unittest.skipUnless(TestClient is not None, "needs aiohttp")
class PoolServerTest(unittest.IsolatedAsyncioTestCase):
    delay = 0.0                 # seconds every engine call of the fake backend spends
    timeout = None              # create_app's decide_timeout
    keys = False                # configure an API key file
    logs = False                # configure the access and request logs
    max_inflight = None

    async def asyncSetUp(self):
        self.dir = tempfile.mkdtemp()
        self.folder = make_folder()
        self.log_path = os.path.join(self.dir, "access.jsonl")
        keys = None
        if self.keys:
            self.keys_path = os.path.join(self.dir, "keys")
            replace_file(self.keys_path, f"# clients\n{KEY_A}\n")
            keys = ApiKeys(self.keys_path)
        options = ServeOptions(api_keys=keys, max_inflight=self.max_inflight,
                               access_log=AccessLog(self.log_path) if self.logs else None,
                               request_log=RequestLog(self.dir) if self.logs else None)
        self.app = create_app(load_model_folder(self.folder), FakeBackend(script=closing, delay=self.delay),
                              "test-model", options=options, pool_status=self.pool_status(),
                              decide_timeout=self.timeout)
        self.server = TestServer(self.app)
        await self.server.start_server(access_log=None)
        self.client = TestClient(self.server)

    def pool_status(self):
        return None             # no /pool/status route unless a test gives the callable

    async def asyncTearDown(self):
        await self.client.close()
        shutil.rmtree(self.dir, ignore_errors=True)
        shutil.rmtree(self.folder, ignore_errors=True)

    async def post(self, body=None, headers=None):
        r = await self.client.post("/v1/systemone", json=BODY if body is None else body, headers=headers)
        return r, await r.json()

    def logged_lines(self, name):
        with open(os.path.join(self.dir, name)) as f:
            return [json.loads(line) for line in f if line.strip()]


class TimeoutTest(PoolServerTest):
    delay = 5.0                 # far past the budget below
    timeout = 0.05
    logs = True
    max_inflight = 2

    async def test_504_with_retry_after_and_logs(self):
        r, out = await self.post()
        self.assertEqual(r.status, 504)
        self.assertEqual(r.headers["Retry-After"], "1")
        self.assertEqual(out["detail"][0]["type"], "timeout")
        self.assertEqual(out["detail"][0]["loc"], ["server"])
        self.assertIn("0.05", out["error"])                 # the message names the seconds of the budget
        self.assertEqual(self.app[INFLIGHT].count, 0)       # the guard released the slot on the way out
        access = self.logged_lines("access.jsonl")
        self.assertEqual([line["status"] for line in access], [504])
        self.assertEqual(access[0]["route"], "/v1/systemone")
        names = [n for n in os.listdir(self.dir) if n.startswith("requests-") and n.endswith(".jsonl")]
        self.assertEqual(len(names), 1)
        self.assertEqual([line["status"] for line in self.logged_lines(names[0])], [504])


class NormalRequestTest(PoolServerTest):
    timeout = 5.0               # a budget that is never reached changes nothing

    async def test_200(self):
        r, out = await self.post()
        self.assertEqual(r.status, 200, out)
        self.assertEqual(set(out), {"answers", "usage", "model"})
        self.assertEqual(list(out["answers"]), ["team", "urgent", "severity"])


class PoolStatusOpenTest(PoolServerTest):
    def pool_status(self):
        return lambda: STATUS

    async def test_no_keys_means_open(self):
        r = await self.client.get("/pool/status")
        self.assertEqual(r.status, 200)
        self.assertEqual(await r.json(), STATUS)


class PoolStatusKeyedTest(PoolServerTest):
    keys = True

    def pool_status(self):
        return lambda: STATUS

    async def test_401_without_key(self):
        r = await self.client.get("/pool/status")
        self.assertEqual(r.status, 401)
        self.assertEqual((await r.json())["detail"][0]["type"], "unauthorized")
        r = await self.client.get("/pool/status", headers={"Authorization": f"Bearer {KEY_A}"})
        self.assertEqual(r.status, 200)
        self.assertEqual(await r.json(), STATUS)


class NoPoolStatusTest(PoolServerTest):
    async def test_route_absent_without_the_callable(self):
        self.assertEqual((await self.client.get("/pool/status")).status, 404)


class BlockingBackend(FakeBackend):
    """Reports when the first read-out starts, then waits for the configured delay."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.started = asyncio.Event()

    async def readout(self, prompt, letter_ids, media=None):
        self.started.set()
        return await super().readout(prompt, letter_ids, media)


class RecordSink(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def read_jsonl(path: str) -> list:
    """Complete JSON lines of a log file; a half-written trailing line is ignored until the next poll."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        return []
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return out


@unittest.skipUnless(TestClient is not None, "needs aiohttp")
class ClientDisconnectTest(unittest.IsolatedAsyncioTestCase):
    """A client that closes its socket mid-inference must cancel the handler at once (as ``serve`` runs it, with
    ``handler_cancellation=True``), free the in-flight slot and still leave a 499 in both logs."""

    delay = 10.0                # far longer than the test waits: cancellation must be what ends the request
    max_inflight = 2

    async def asyncSetUp(self):
        self.dir = tempfile.mkdtemp()
        self.folder = make_folder()
        self.log_path = os.path.join(self.dir, "access.jsonl")
        self.content_dir = os.path.join(self.dir, "requests")
        self.backend = BlockingBackend(script=closing, delay=self.delay)
        options = ServeOptions(max_inflight=self.max_inflight, access_log=AccessLog(self.log_path),
                               request_log=RequestLog(self.content_dir))
        self.app = create_app(load_model_folder(self.folder), self.backend, "test-model", options=options)
        self.sink = RecordSink()
        logger = logging.getLogger("startlux_decide.server")
        logger.addHandler(self.sink)
        self.addCleanup(logger.removeHandler, self.sink)
        self.runner = web.AppRunner(self.app, handler_cancellation=True, shutdown_timeout=1.0)
        await self.runner.setup()
        self.port = free_port()
        self.site = web.TCPSite(self.runner, "127.0.0.1", self.port)
        await self.site.start()

    async def asyncTearDown(self):
        await self.runner.cleanup()
        shutil.rmtree(self.dir, ignore_errors=True)
        shutil.rmtree(self.folder, ignore_errors=True)

    def request_lines(self) -> list:
        if not os.path.isdir(self.content_dir):
            return []
        out = []
        for name in sorted(os.listdir(self.content_dir)):
            if name.startswith("requests-") and name.endswith(".jsonl"):
                out += read_jsonl(os.path.join(self.content_dir, name))
        return out

    async def wait_for_logs(self, timeout: float = 5.0):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            access, requests = read_jsonl(self.log_path), self.request_lines()
            if access and requests:
                return access, requests
            await asyncio.sleep(0.02)
        self.fail(f"disconnect logs did not appear within {timeout}s")

    async def test_disconnect_cancels_handler_and_logs_499(self):
        t0 = time.perf_counter()
        _reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        payload = json.dumps(BODY).encode()
        writer.write(b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     b"Content-Length: " + str(len(payload)).encode() + b"\r\nConnection: close\r\n\r\n" + payload)
        await writer.drain()
        await asyncio.wait_for(self.backend.started.wait(), 5.0)
        self.assertEqual(self.app[INFLIGHT].count, 1)
        writer.close()
        await writer.wait_closed()
        access, requests = await self.wait_for_logs()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, self.delay / 2)            # cancelled at once, not after the engine delay
        self.assertEqual(self.app[INFLIGHT].count, 0)      # the guard released the slot on the way out
        self.assertEqual(len(access), 1)
        self.assertEqual(access[0]["status"], 499)
        self.assertEqual(set(access[0]), ACCESS_FIELDS)     # same fields as any ordinary access line
        self.assertEqual(access[0]["route"], "/v1/systemone")
        self.assertEqual(len(requests), 1)
        line = requests[0]
        self.assertEqual(line["status"], 499)
        self.assertIs(line["cancelled"], True)
        self.assertIsNone(line["response"])
        self.assertEqual(line["request"], BODY)             # the body had been read; it is kept as it was
        self.assertEqual(set(line), REQUEST_FIELDS | {"cancelled"})
        self.assertFalse(any("CancelledError" in r.getMessage() for r in self.sink.records))


if __name__ == "__main__":
    unittest.main()
