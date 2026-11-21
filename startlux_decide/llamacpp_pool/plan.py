"""How many ``llama-server`` processes the pool runs and on which argv: the growth loop, pure in the sense that it does
no I/O itself.

The children are identical (same flags, same GGUF, same context), so one child's measured cost is every child's cost.
``grow`` drives two callables the runner owns:

* ``free_mb()`` — the device's free memory, as ``nvidia-smi --query-gpu=memory.free`` reports it (total minus every
  compute app). This is what decides "fits or not", so anything else on the card (driver, another job) is accounted
  for automatically. A measured *delta* of global free was rejected for the cost of one child: it mixes in unrelated
  processes' fluctuation and the driver's drift. The child's own allocation by PID is the same number without the
  noise; the global delta stays only as ``grow``'s fallback when the handle does not report a cost.
* ``start_one(index)`` — spawn one child and return a handle that exposes ``cost_mb`` (its own VRAM in MB, or ``None``
  when the driver does not report PIDs). The planner only needs that one attribute; see ``LaneHandle`` below.

Growth, literally (docs/llamacpp_pool.md §7): process 1 (index 0) is started first and **any** ``StartFailed`` there is
fatal — the caller turns it into a start error — because a wrong config, path, build or port must not be served as a
one-process pool. Before every later process the loop asks whether ``free - LLAMACPP_VRAM_RESERVE_MB`` is at least
``1.2 * max(costs)``; if not, growth stops with ``growth_stopped = "vram"``. A later ``StartFailed`` is not
automatically "the card is full": its recorded reason (``vram`` only for an OOM-shaped log tail, else ``start failed``
or ``port busy``) goes into ``growth_stopped``, so a bad flag is not disguised as a full card.
``LLAMACPP_MAX_PROCS`` caps the count when non-zero (a cap reached is the configured size, not a failure, so
``growth_stopped`` stays ``None``).

The planner never chooses ports: a child's port is ``config.base_port + index``, which the runner binds. Keeping the
port out of the plan is what lets ``child_argv`` pin the exact argv of §6 without a process, and lets the runner refuse
a port that already answers before it spawns anything (a leftover ``llama-server`` from an earlier run, possibly with
another model or context, is never connected to).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .config import PoolConfig

OOM_WORDS = ("out of memory", "failed to allocate")
HEADROOM = 1.2                      # a child costs at least max(costs); allocator and KV-buffer jitter need more


@dataclass(frozen=True)
class StartFailed(Exception):
    """One child did not become ready. ``index`` is its growth index, ``reason`` is what ``growth_stopped`` records
    (``"vram"``, ``"start failed"`` or ``"port busy"``) and ``log_tail`` is the last lines of its log (or the readiness
    gate's complaint), which the caller prints.

    ``"vram"`` is only kept when the log tail looks like a CUDA allocation failure; otherwise it is downgraded to
    ``"start failed"`` in ``__post_init__``, so a caller cannot label a crash or a bad flag as a full card. Frozen so a
    failure that crossed a thread boundary cannot be mutated; the exception's message is ``reason`` plus the tail.
    """
    index: int
    reason: str
    log_tail: str

    def __post_init__(self) -> None:
        if self.reason == "vram" and not looks_oom(self.log_tail):
            object.__setattr__(self, "reason", "start failed")

    def __str__(self) -> str:
        return f"process {self.index} failed to start ({self.reason}): {self.log_tail}"


def looks_oom(tail: str) -> bool:
    """True when a log tail mentions a CUDA allocation failure (case-insensitive)."""
    lowered = (tail or "").lower()
    return any(word in lowered for word in OOM_WORDS)


@dataclass(frozen=True)
class GrowthResult:
    """What growth achieved: the number of children started, their measured costs in MB (one per child the driver
    reported) and, when growth stopped because of a problem or the VRAM rule, the reason."""
    started: int
    costs_mb: tuple[int, ...]
    growth_stopped: str | None


def child_argv(config: PoolConfig, port: int) -> list[str]:
    """The exact argv of one child (docs/llamacpp_pool.md §6).

    ``--parallel 1`` and ``--ctx-checkpoints 0`` are load-bearing: the Instant reading needs the whole prompt in one
    micro-batch and one slot, and checkpoints would cut it. ``-b``/``-ub`` equal ``LLAMACPP_BATCH`` so the micro-batch
    holds the longest prompt; the image token bounds are the engine's pixel bounds in tokens. ``-ngl 999``,
    ``--no-webui`` and ``--no-slots`` exist on llama.cpp master and are assumed on the pinned build; an unknown flag
    makes ``llama-server`` exit immediately, so the first start proves or disproves them.
    """
    return [config.binary,
            "--model", config.gguf, "--mmproj", config.mmproj,
            "--parallel", "1", "--ctx-checkpoints", "0",
            "--ctx-size", str(config.ctx), "-b", str(config.batch), "-ub", str(config.batch),
            "--image-min-tokens", "64", "--image-max-tokens", "1024",
            "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "999", "--no-webui", "--no-slots"]


def grow(config: PoolConfig, free_mb: Callable[[], int],
         start_one: Callable[[int], object]) -> GrowthResult:
    """Start children one at a time until the card would not hold another one, the cap is reached or a start fails
    (module docstring).

    ``start_one(index)`` returns a handle; the planner reads ``handle.cost_mb`` (``int | None``) — that attribute is
    the whole duck type, documented here rather than forced onto a base class nobody else needs. When the handle does
    not report a cost, the drop of ``free_mb()`` across the start is the fallback; a non-positive drop is not recorded,
    so a driver that reports nothing never makes the stop rule fire on a bogus zero.
    """
    costs: list[int] = []
    stopped: str | None = None

    handle = start_one(0)                                  # index 0: a failure propagates, the caller decides
    started = 1
    cost = getattr(handle, "cost_mb", None)
    if cost is not None:
        costs.append(int(cost))

    while not config.max_procs or started < config.max_procs:
        free = int(free_mb())
        if costs and free - config.vram_reserve_mb < HEADROOM * max(costs):
            stopped = "vram"
            break
        try:
            handle = start_one(started)
        except StartFailed as failure:
            stopped = failure.reason
            break
        started += 1
        cost = getattr(handle, "cost_mb", None)
        if cost is not None:
            costs.append(int(cost))
        else:
            delta = free - int(free_mb())
            if delta > 0:
                costs.append(delta)

    return GrowthResult(started=started, costs_mb=tuple(costs), growth_stopped=stopped)
