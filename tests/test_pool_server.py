"""The llama.cpp pool's two hooks in the existing server (docs/llamacpp_pool.md §4 touch point 3, §9): the read-only
GET /pool/status that is open without keys and 401 with them, and the decide_timeout that answers 504 with
Retry-After while still writing the access and request logs. Needs aiohttp."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest

from startlux_decide.backends.fake import FakeBackend
from startlux_decide.modelcfg import load_model_folder
from startlux_decide.serving import AccessLog, ApiKeys, RequestLog, ServeOptions

from .folders import make_folder
from .test_pipeline import QUESTIONS, closing
from .test_serving_files import KEY_A, replace_file

try:
    from aiohttp.test_utils import TestClient, TestServer

    from startlux_decide.server import INFLIGHT, create_app
except ImportError:                       # the pure-logic suite runs without aiohttp
    TestClient = None

STATUS = {"quant": "Q8_0", "ctx": 16384, "size": 2, "live": 2, "processes": [{"port": 18081, "state": "live"}]}
BODY = {"state": "charged twice", "questions": QUESTIONS}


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


if __name__ == "__main__":
    unittest.main()
