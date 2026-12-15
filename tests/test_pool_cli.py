"""`serve` resolves its four business options before it touches a model (docs/llamacpp_pool.md §4, §5).

These tests pin the precedence rule (explicit command line > `.env`/environment > built-in default) and the split of
duties between the generic resolver and the pool's `load_config`: a vllm run with an unrelated `.env` must never be
asked for `LLAMACPP_BIN`, and a typo'd `BACKEND` must exit instead of falling into the MLX branch.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from startlux_decide import cli
from startlux_decide.llamacpp_pool.config import PoolConfig

try:
    from aiohttp import web as aiohttp_web
except ImportError:                                        # the stdlib-only environment
    aiohttp_web = None

MODEL = "/models/StartLux-Decision-v1.1-0.8B-Instant"


def write_env(path: str, values: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for key, value in values.items():
            f.write(f"{key}={value}\n")


def pool_env(model_dir: str = MODEL, port: str = "8091", **extra) -> dict:
    values = {"BACKEND": "llamacpp-pool", "MODEL_DIR": model_dir, "SERVE_PORT": port,
              "LLAMACPP_BIN": "/opt/llama.cpp/build/bin/llama-server",
              "LLAMACPP_GGUF": "/models/StartLux-Decision-Q8_0.gguf",
              "LLAMACPP_MMPROJ": "/models/mmproj-F16.gguf",
              "LLAMACPP_QUANT": "Q8_0",
              "LLAMACPP_LOG_DIR": "/tmp/llamacpp-logs",
              "LLAMACPP_SERVE_TIMEOUT_S": "120"}
    values.update(extra)
    return values


class FakePool:
    """Everything `cmd_serve` needs of `LlamaCppPool`: construction, `status()` and an awaitable `close()`."""

    instances: list["FakePool"] = []

    def __init__(self, config, tokenizer, **kwargs):
        self.config = config
        self.tokenizer = tokenizer
        self.kwargs = kwargs
        self.closed = 0
        FakePool.instances.append(self)

    def status(self) -> dict:
        return {"started": 0, "processes": []}

    async def close(self) -> None:
        self.closed += 1


@unittest.skipUnless(aiohttp_web is not None, "cmd_serve imports aiohttp")
class ServeResolutionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="startlux_cli_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cwd = os.getcwd()
        self.addCleanup(os.chdir, self.cwd)
        self.folder = types.SimpleNamespace(kind="instant", bidirectional=True)
        FakePool.instances = []
        # An isolated environment: the tests state every variable they rely on.
        self.environ = mock.patch.dict(os.environ, {}, clear=True)
        self.environ.start()
        self.addCleanup(self.environ.stop)
        self.patches = [
            mock.patch("startlux_decide.cli.load_model_folder", return_value=self.folder),
            mock.patch("startlux_decide.cli.load_tokenizer", return_value=object()),
            mock.patch("startlux_decide.pipeline.default_controls",
                       return_value=types.SimpleNamespace(budget=1024)),
            mock.patch("startlux_decide.server.create_app", return_value=object()),
            mock.patch.object(aiohttp_web, "run_app"),
            mock.patch("startlux_decide.llamacpp_pool.LlamaCppPool", FakePool),
        ]
        started = [p.start() for p in self.patches]
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])
        self.create_app = started[3]
        self.run_app = started[4]

    def env_file(self, values: dict) -> str:
        path = os.path.join(self.tmp, ".env")
        write_env(path, values)
        return path

    def run_serve(self, *argv):
        return cli.main(["serve", *argv])

    # ------------------------------------------------------------------ 1. no arguments at all
    def test_no_arguments_starts_the_pool_from_the_dot_env(self):
        self.env_file(pool_env())
        os.chdir(self.tmp)
        self.assertEqual(self.run_serve(), 0)
        self.assertEqual(len(FakePool.instances), 1)
        pool = FakePool.instances[0]
        self.assertIsInstance(pool.config, PoolConfig)
        self.assertEqual(pool.config.serve_port, 8091)
        self.assertEqual(pool.config.model_dir, MODEL)
        kwargs = self.create_app.call_args.kwargs
        self.assertEqual(kwargs["decide_timeout"], 120.0)
        self.assertEqual(kwargs["pool_status"], pool.status)
        self.assertEqual(pool.closed, 1)

    def test_run_app_cancels_handlers_when_the_client_disconnects(self):
        self.env_file(pool_env())
        os.chdir(self.tmp)
        self.assertEqual(self.run_serve(), 0)
        self.assertIs(self.run_app.call_args.kwargs["handler_cancellation"], True)

    # ------------------------------------------------------------------ 2. command line and environment win
    def test_explicit_options_and_the_environment_beat_the_file(self):
        self.env_file(pool_env(port="8091", SERVE_HOST="10.9.9.9"))
        other = "/models/other-folder"
        os.chdir(self.tmp)
        with mock.patch.dict(os.environ, {"SERVE_HOST": "0.0.0.0"}):
            self.assertEqual(self.run_serve("--port", "9000", "--model", other), 0)
        self.assertEqual(self.run_app.call_args.kwargs["port"], 9000)
        self.assertEqual(self.run_app.call_args.kwargs["host"], "0.0.0.0")
        cli.load_model_folder.assert_called_once_with(other)
        cli.load_tokenizer.assert_called_once_with(other)

    # ------------------------------------------------------------------ 3. load_config only in the pool branch
    def test_missing_llamacpp_key_names_the_key(self):
        values = pool_env()
        del values["LLAMACPP_BIN"]
        self.env_file(values)
        with self.assertRaises(SystemExit) as cm:
            self.run_serve("--config", os.path.join(self.tmp, ".env"))
        self.assertIn("LLAMACPP_BIN", str(cm.exception))

    # ------------------------------------------------------------------ 4. non-pool runs never need the pool keys
    def test_vllm_needs_a_model_and_never_reads_the_pool_config(self):
        self.env_file({"BACKEND": "vllm", "SERVE_PORT": "8092"})
        with self.assertRaises(SystemExit):
            self.run_serve("--config", os.path.join(self.tmp, ".env"))
        with mock.patch("startlux_decide.llamacpp_pool.config.load_config") as load_config:
            self.assertEqual(self.run_serve("--config", os.path.join(self.tmp, ".env"),
                                            "--model", MODEL, "--vllm-url", "8001"), 0)
            load_config.assert_not_called()

    # ------------------------------------------------------------------ 5. a typo and a bad port are errors
    def test_unknown_backend_in_the_file_exits(self):
        self.env_file({"BACKEND": "llamacpm"})
        with self.assertRaises(SystemExit) as cm:
            self.run_serve("--config", os.path.join(self.tmp, ".env"))
        self.assertIn("llamacpm", str(cm.exception))

    def test_non_integer_serve_port_names_the_key(self):
        self.env_file({"BACKEND": "vllm", "SERVE_PORT": "abc"})
        with self.assertRaises(SystemExit) as cm:
            self.run_serve("--config", os.path.join(self.tmp, ".env"))
        self.assertIn("SERVE_PORT", str(cm.exception))

    # ------------------------------------------------------------------ 6. the file itself
    def test_explicit_missing_config_exits(self):
        missing = os.path.join(self.tmp, "absent.env")
        with self.assertRaises(SystemExit) as cm:
            self.run_serve("--config", missing)
        self.assertIn(missing, str(cm.exception))

    def test_absent_default_dot_env_is_fine_with_everything_on_the_command_line(self):
        os.chdir(self.tmp)
        self.assertEqual(self.run_serve("--model", MODEL, "--backend", "vllm", "--vllm-url", "8001",
                                        "--host", "127.0.0.2", "--port", "9001"), 0)
        self.assertEqual(self.run_app.call_args.kwargs["host"], "127.0.0.2")
        self.assertEqual(self.run_app.call_args.kwargs["port"], 9001)


class ModuleEntryTest(unittest.TestCase):
    """`python -m startlux_decide` is the form the docs deploy; it must run the same parser as the console script."""

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def run_module(self, *args: str, cwd: str = None) -> subprocess.CompletedProcess:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([self.ROOT, os.environ.get("PYTHONPATH", "")]))
        return subprocess.run([sys.executable, "-m", "startlux_decide", *args],
                              capture_output=True, text=True, cwd=cwd or self.ROOT, env=env)

    def test_help_lists_the_commands_of_the_console_script(self):
        done = self.run_module("--help")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("serve", done.stdout)
        # The backend names live in `serve --help`, not in the top-level command list.
        serve_help = self.run_module("serve", "--help")
        self.assertEqual(serve_help.returncode, 0, serve_help.stderr)
        self.assertIn("llamacpp-pool", serve_help.stdout)

    @unittest.skipUnless(aiohttp_web is not None, "cmd_serve imports aiohttp")
    def test_serve_reaches_the_shared_resolver(self):
        missing = os.path.join(tempfile.mkdtemp(prefix="startlux_cwd_"), "absent.env")
        self.addCleanup(shutil.rmtree, os.path.dirname(missing), True)
        done = self.run_module("serve", "--config", missing, cwd=os.path.dirname(missing))
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(missing, done.stderr)
