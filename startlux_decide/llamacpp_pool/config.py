"""Configuration of the llama.cpp process pool: a minimal ``.env`` reader and the validated ``PoolConfig``.

The business process (``startlux-decide serve``) is the only reader of its ``.env``; the children it spawns receive
plain argv and environment. One ``.env`` carries both the business-process keys (``BACKEND``, ``MODEL_DIR``,
``SERVE_HOST``, ``SERVE_PORT``) and the child start-up parameters (``LLAMACPP_*``), so a deployment is "start this one
process", not "type a long command plus a config file".

Precedence is stated once: **explicit command-line value > ``.env`` > built-in default** (docs/llamacpp_pool.md §5).
``read_env_file`` reads the file, ``merge_env`` lets the real environment win over it, and ``load_config`` turns the
result into a ``PoolConfig``; the CLI resolves the four business keys itself and calls ``load_config`` only for the
``llamacpp-pool`` backend, so a vllm run with an unrelated ``.env`` is never asked for ``LLAMACPP_BIN``.

The parser is deliberately minimal, because the repository does not depend on a dotenv package and a second reader of
the environment is exactly what decision #15 forbids: ``KEY=VALUE`` per line, blank lines and ``#`` lines skipped, an
optional ``export `` prefix dropped, a matching pair of surrounding quotes removed. There is no ``$VAR`` expansion, no
inline comment (``KEY=value # note`` keeps ``# note`` in the value) and no multi-line value; those features would need
a grammar nobody specified. A malformed line is a ``ConfigError`` naming the line number and never the value, so a
secret does not end up in a traceback.

Path keys (``LLAMACPP_BIN``, ``LLAMACPP_GGUF``, ``LLAMACPP_MMPROJ``, ``LLAMACPP_LOG_DIR``) and ``LLAMACPP_QUANT`` have
no code default: a missing one is an error naming the key. A guessed path would silently point the run at another
machine's layout. Every numeric key is range-checked, and ``LLAMACPP_QUANT`` must appear in the GGUF file's basename,
because a free-text label that disagrees with the weights would lie in ``/pool/status``.

``load_config`` is pure: it never touches the disk, so tests can pin every rule with a mapping. The only disk access in
this module is ``read_env_file``, which treats a missing file as "no values" (env-only configuration) and a non-UTF-8
file as a configuration error.

Two timeouts are not one: ``LLAMACPP_REQUEST_TIMEOUT_S`` is the per-call **compute** budget that judges a child (the
clock starts when the child computes, not when the request arrives), while ``LLAMACPP_SERVE_TIMEOUT_S`` is the
per-request budget that only decides between a 200 and a 504. ``LLAMACPP_MAX_COMPUTE`` caps how many children compute
at once: the GPU is one device, so queueing is a decision, not an accident.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Mapping

BIDIR_CHOICES = ("server", "off")
DEFAULT_BACKOFF = (1.0, 2.0, 4.0)


class ConfigError(ValueError):
    """A configuration problem. The message names the offending key, never its value, and a malformed ``.env`` line
    adds the line number."""


@dataclass(frozen=True)
class PoolConfig:
    """Everything the pool derives from one ``.env`` (or the equivalent environment variables).

    The first four fields belong to the business process rather than to a child; they live here so the CLI and the
    pool share one type. ``model_dir`` stays ``None`` when unset: the CLI decides whether the chosen backend needs it.
    """
    backend: str
    model_dir: str | None
    serve_host: str
    serve_port: int
    binary: str
    gguf: str
    mmproj: str
    quant: str
    ctx: int
    batch: int
    gpu: str | None
    base_port: int
    max_procs: int
    vram_reserve_mb: int
    ready_timeout_s: float
    request_timeout_s: float
    serve_timeout_s: float
    attempts: int
    max_compute: int
    restart_limit: int
    backoff_s: tuple[float, ...]
    probe_interval_s: float
    log_dir: str
    bidir: str


def merge_env(file_values: Mapping[str, str], environ: Mapping[str, str]) -> dict[str, str]:
    """The ``.env`` values with the real environment laid over them: a real environment variable wins over the file.
    One definition, so the CLI and the pool cannot disagree about the precedence."""
    merged = dict(file_values)
    merged.update(environ)
    return merged


def read_env_file(path: str) -> dict[str, str]:
    """Read a ``.env`` file (module docstring for the grammar). A missing file is ``{}``; a non-UTF-8 file and a
    malformed line are ``ConfigError``; a malformed line names the line number, never the value."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError as e:
        raise ConfigError(f"{path}: not UTF-8 ({e.reason} at byte {e.start})") from None
    values: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key or any(c.isspace() for c in key):
            raise ConfigError(f"{os.fspath(path)}: malformed line {lineno}: expected KEY=VALUE")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def load_config(env: Mapping[str, str]) -> PoolConfig:
    """The validated configuration of one pool run (module docstring). Pure: never touches the disk.

    A missing required key, a value outside its range, a ``LLAMACPP_QUANT`` that does not appear in the GGUF basename
    and a ``STARTLUX_LLAMACPP_BIDIR`` other than ``server``/``off`` are ``ConfigError`` naming the key.
    """
    backend = _text(env, "BACKEND", "vllm")
    model_dir = _optional(env, "MODEL_DIR")
    serve_host = _text(env, "SERVE_HOST", "127.0.0.1")
    serve_port = _number(env, "SERVE_PORT", 8090, int, 1024, 65535)

    binary = _required(env, "LLAMACPP_BIN")
    gguf = _required(env, "LLAMACPP_GGUF")
    mmproj = _required(env, "LLAMACPP_MMPROJ")
    log_dir = _required(env, "LLAMACPP_LOG_DIR")
    quant = _required(env, "LLAMACPP_QUANT")

    ctx = _number(env, "LLAMACPP_CTX", 16384, int, 1024, None)
    batch = _number(env, "LLAMACPP_BATCH", ctx, int, 1, None)
    gpu = _optional(env, "LLAMACPP_GPU")
    base_port = _number(env, "LLAMACPP_BASE_PORT", 18081, int, 1024, 65535)
    max_procs = _number(env, "LLAMACPP_MAX_PROCS", 0, int, 0, None)
    vram_reserve_mb = _number(env, "LLAMACPP_VRAM_RESERVE_MB", 1024, int, 0, None)
    ready_timeout_s = _number(env, "LLAMACPP_READY_TIMEOUT_S", 90.0, float, 0, None, strict_min=True)
    request_timeout_s = _number(env, "LLAMACPP_REQUEST_TIMEOUT_S", 10.0, float, 0, None, strict_min=True)
    serve_timeout_s = _number(env, "LLAMACPP_SERVE_TIMEOUT_S", 60.0, float, 0, None, strict_min=True)
    attempts = _number(env, "LLAMACPP_ATTEMPTS", 1, int, 1, None)
    max_compute = _number(env, "LLAMACPP_MAX_COMPUTE", 2, int, 1, None)
    restart_limit = _number(env, "LLAMACPP_RESTART_LIMIT", 3, int, 1, None)
    probe_interval_s = _number(env, "LLAMACPP_PROBE_INTERVAL_S", 15.0, float, 0, None)
    backoff_s = _backoff(env)
    bidir = _text(env, "STARTLUX_LLAMACPP_BIDIR", "server")
    if bidir not in BIDIR_CHOICES:
        raise ConfigError("STARTLUX_LLAMACPP_BIDIR must be 'server' (the Instant reading) or 'off' (an explicit "
                          "measurement override)")
    if quant not in os.path.basename(gguf):
        raise ConfigError(f"LLAMACPP_QUANT {quant!r} does not appear in the name of LLAMACPP_GGUF "
                          f"({os.path.basename(gguf)}): the label must name the weights actually served")
    return PoolConfig(backend=backend, model_dir=model_dir, serve_host=serve_host, serve_port=serve_port,
                      binary=binary, gguf=gguf, mmproj=mmproj, quant=quant, ctx=ctx, batch=batch, gpu=gpu,
                      base_port=base_port, max_procs=max_procs, vram_reserve_mb=vram_reserve_mb,
                      ready_timeout_s=ready_timeout_s, request_timeout_s=request_timeout_s,
                      serve_timeout_s=serve_timeout_s, attempts=attempts, max_compute=max_compute,
                      restart_limit=restart_limit,
                      backoff_s=backoff_s, probe_interval_s=probe_interval_s, log_dir=log_dir, bidir=bidir)


def _text(env: Mapping[str, str], key: str, default: str) -> str:
    value = env.get(key)
    return default if value is None or not value.strip() else value.strip()


def _optional(env: Mapping[str, str], key: str) -> str | None:
    value = env.get(key)
    return None if value is None or not value.strip() else value.strip()


def _required(env: Mapping[str, str], key: str) -> str:
    value = env.get(key)
    if value is None or not value.strip():
        raise ConfigError(f"{key} is required (there is no default: a guessed path or label would silently point the "
                          "run at another machine's layout)")
    return value.strip()


def _number(env: Mapping[str, str], key: str, default: float, cast, lo: float, hi: float | None,
            strict_min: bool = False):
    """One numeric key, range-checked. `strict_min` makes the lower bound exclusive (timeouts are > 0)."""
    raw = env.get(key)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = cast(raw.strip())
        except ValueError:
            kind = "an integer" if cast is int else "a number"
            raise ConfigError(f"{key} must be {kind}, got {raw.strip()!r}") from None
        if isinstance(value, float) and not math.isfinite(value):
            raise ConfigError(f"{key} must be a finite number")
    too_low = value <= lo if strict_min else value < lo
    if too_low or (hi is not None and value > hi):
        bound = (f"greater than {lo:g}" if strict_min else f"at least {lo:g}")
        if hi is not None:
            bound += f" and at most {hi:g}"
        raise ConfigError(f"{key} must be {bound}, got {value!r}")
    return value


def _backoff(env: Mapping[str, str]) -> tuple[float, ...]:
    """``LLAMACPP_BACKOFF_S``: a comma list of positive seconds, default ``1,2,4``."""
    raw = env.get("LLAMACPP_BACKOFF_S")
    if raw is None or not raw.strip():
        return DEFAULT_BACKOFF
    try:
        values = tuple(float(part.strip()) for part in raw.split(","))
    except ValueError:
        raise ConfigError("LLAMACPP_BACKOFF_S must be a comma list of positive numbers, for example 1,2,4") from None
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ConfigError("LLAMACPP_BACKOFF_S must be a non-empty comma list of positive numbers, for example 1,2,4")
    return values
