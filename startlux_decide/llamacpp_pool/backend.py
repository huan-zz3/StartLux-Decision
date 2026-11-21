"""A ``Backend`` over N ``llama-server`` processes: round robin over questions, a bounded move chain on failure.

Composition, not inheritance and not a copy (docs/llamacpp_pool.md §3). One ``LlamaCppBackend`` is built per child and
the pool forwards to the lane's instance, so the llama.cpp protocol (logit bias, ``post_sampling_probs``, ``top_k``,
the image prompt object) has exactly one implementation and cannot drift. What the pool owns is the new part: choosing
a lane, timing out and moving; every call is stateless and deterministic because Instant folders never generate, so the
answer does not depend on which child computes it.

``lane()`` is called once per question by ``Decider._run``, and every call of that question (knock-out reads, the first
read-out, the thought chunks, the after-thought read-out) goes through the returned lane object. The pool therefore
picks one live, non-suspect child per question and returns a **movable pointer**: the object forwards to whichever live
child it currently points at, and its ``readout``/``generate`` run the move chain.

The move rule (§3, §15 #1):

* only ``BackendError`` moves. ``request_json`` collapses a connection error, a timeout and a 5xx into that one class,
  so the pool does not pretend to tell them apart — the response is the same for all: mark the child suspect (that is
  the whole operational meaning of "the dead child leaves the live set at once") and let the runner's ``poll()`` decide
  dead vs merely wedged. ``BackendRequestError`` (422, for example a prompt longer than the context) is **never**
  moved: another child would refuse it identically, and retrying would hide the caller's own error.
* the call tries every live, non-suspect child **at most once**, in round-robin order starting after the failed one.
  The bound matters: without it a systemic failure loops or waits unboundedly, and the outer
  ``LLAMACPP_SERVE_TIMEOUT_S`` (the server's ``wait_for``) is what bounds the worst case of a timed-out hop.
* on success the lane **stays** on the new child for the rest of the question; a moved call increments ``lane_moves``
  once (moved calls, not questions: a knock-out group can move several calls of one question).
* no live child raises ``BackendError("the pool has no live processes ...")``; an exhausted chain raises
  ``BackendError("every live child failed the call: ...")`` naming the last failure. Neither silently waits.

``lane()`` also checks ``handle.alive()`` at pick time, so a child that exited between two requests is never handed out
within the runner's ~1 s reaction window. ``alive()`` is the only thing the pool needs from a handle; the duck type is
documented here instead of forced onto a base class.

Start-up: the runner starts the children, then every lane backend is ``start()``ed (one ``/props`` each) so the pool
knows the children's ``n_ctx`` and each lane's ``reads_images``/``media_marker`` — the pipeline reads ``reads_images``
on the pool and ``media_marker`` on the lane, so both must be set. ``context_length`` comes from the first lane, and a
lane whose ``n_ctx`` differs from ``LLAMACPP_CTX`` is refused: a wrong context would mis-size the thought budget.
A first child that fails to start is the plan's "exit non-zero with the reason" (docs/llamacpp_pool.md §8), so
``start()`` converts ``plan.StartFailed`` into ``SystemExit`` **here**: the CLI's ``main()`` lets a ``SystemExit``
print its message without a traceback, and the runner has already stopped what it spawned by the time the failure
surfaces (``Runner.start()`` keeps raising ``StartFailed`` — that is its contract and its tests assert it). Only that
exception is converted; ``KeyboardInterrupt`` and ``asyncio.CancelledError`` are not ``StartFailed`` and stay
themselves.
``streams`` and ``caches_prefixes`` stay false, and no ``prefill`` is offered: Instant does not think and the folder is
bidirectional, so the pipeline never shares a prefix.

``STARTLUX_LLAMACPP_BIDIR`` is written to the process environment before the lanes are built, because
``LlamaCppBackend`` reads it itself; the pool is the single writer of that variable (§5). ``close()`` is idempotent and
also stops the runner, because the server's cleanup and ``cmd_serve``'s ``finally`` may both call it.
"""
from __future__ import annotations

import os

from ..backends.base import Backend, BackendError, BackendRequestError
from ..backends.llamacpp import LlamaCppBackend
from . import plan
from . import status as status_module
from .config import PoolConfig
from .runner import Runner

NO_LIVE = "the pool has no live processes: every child is dead, suspect or restarting"


class _Lane:
    """One child and its ``LlamaCppBackend``. ``suspect`` excludes it from picks until a runner probe passes.

    Suspect is one fact, not two: when the handle exposes ``suspect`` (the runner's ``Child`` does) the value is kept
    there, so a probe that passes in the background re-admits the lane without a second copy drifting out of date.
    Handles without the attribute (test doubles, a bare port) keep a local flag.
    """

    def __init__(self, handle, backend: LlamaCppBackend):
        self.handle = handle
        self.backend = backend
        self._suspect = False

    @property
    def suspect(self) -> bool:
        return bool(getattr(self.handle, "suspect", self._suspect))

    @suspect.setter
    def suspect(self, value: bool) -> None:
        self._suspect = value
        if hasattr(self.handle, "suspect"):
            self.handle.suspect = value

    def alive(self) -> bool:
        return bool(self.handle.alive())


class PoolLane:
    """One question's movable pointer into the pool (module docstring).

    It forwards the two primitives, and exposes the lane fields the pipeline reads on a lane object
    (``reads_images``, ``media_marker``, ``context_length``) from whichever child it currently points at.
    """

    def __init__(self, pool: "LlamaCppPool", index: int):
        self._pool = pool
        self._index = index

    @property
    def backend(self) -> LlamaCppBackend:
        return self._pool._lanes[self._index].backend

    @property
    def reads_images(self) -> bool:
        return self.backend.reads_images

    @property
    def media_marker(self) -> str:
        return self.backend.media_marker

    @property
    def whole_image_prompt(self) -> bool:
        return self.backend.whole_image_prompt

    @property
    def context_length(self) -> int | None:
        return self.backend.context_length

    async def readout(self, prompt: str, letter_ids, media=None) -> list[float]:
        return await self._pool._call(self, "readout", prompt, letter_ids, media=media)

    async def generate(self, prompt: str, max_tokens: int, sampling, stop, seed: int, media=None):
        return await self._pool._call(self, "generate", prompt, max_tokens, sampling, stop, seed, media=media)


class LlamaCppPool(Backend):
    """The pool as the pipeline and ``/health`` see it (module docstring)."""

    name = "llamacpp-pool"
    streams = False
    caches_prefixes = False
    reads_images = True

    def __init__(self, config: PoolConfig, tokenizer, *, runner: Runner | None = None,
                 transport_factory=None, bidirectional: bool = True):
        self.config = config
        self.tokenizer = tokenizer
        self.bidirectional = bidirectional
        self.runner = runner if runner is not None else Runner(config)
        self._transport_factory = transport_factory
        self.context_length: int | None = None
        self.lane_moves = 0
        self._lanes: list[_Lane] = []
        self._next = 0
        self._closed = False
        # The lanes read this themselves (backends/llamacpp.py); write it before any is built.
        os.environ["STARTLUX_LLAMACPP_BIDIR"] = config.bidir

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        """Start the children, then one lane backend each (one ``/props`` per lane); refuse a wrong context.

        A first child that never came up is ``SystemExit`` (module docstring): the plan's clean start error, printed
        by the CLI without a traceback. ``Runner.start()`` has already stopped everything it spawned.
        """
        try:
            await self.runner.start()
        except plan.StartFailed as failure:
            raise SystemExit(f"the pool could not start: {failure}") from None
        built: list[_Lane] = []
        try:
            for handle in self.runner.handles():
                url = f"http://127.0.0.1:{handle.port}"
                transport = self._transport_factory(url) if self._transport_factory is not None else None
                backend = LlamaCppBackend(url, self.tokenizer, self.bidirectional,
                                          timeout=self.config.request_timeout_s,
                                          attempts=self.config.attempts, transport=transport)
                await backend.start()
                if backend.context_length != self.config.ctx:
                    raise BackendError(f"the child on port {handle.port} reports n_ctx {backend.context_length}, "
                                       f"LLAMACPP_CTX is {self.config.ctx}")
                built.append(_Lane(handle, backend))
            if not built:
                raise BackendError("the pool started no live process to serve with")
        except BaseException:
            await self._close_lanes(built)
            await self.runner.stop()
            raise
        self._lanes = built
        self.context_length = built[0].backend.context_length

    async def close(self) -> None:
        """Close the lanes and stop the children. Idempotent."""
        if self._closed:
            return
        self._closed = True
        await self._close_lanes(self._lanes)
        self._lanes = []
        await self.runner.stop()

    @staticmethod
    async def _close_lanes(lanes: list[_Lane]) -> None:
        for lane in lanes:
            await lane.backend.close()

    # ------------------------------------------------------------------ primitives (lane-pinned)
    async def readout(self, prompt: str, letter_ids, media=None) -> list[float]:
        """One read-out on a freshly picked lane. The pipeline calls ``lane()`` itself; this keeps the class a concrete
        ``Backend`` for callers that do not keep a lane (one call, one pick)."""
        return await self.lane().readout(prompt, letter_ids, media=media)

    async def generate(self, prompt: str, max_tokens: int, sampling, stop, seed: int, media=None):
        """One generation on a freshly picked lane (Instant folders never think; see the module docstring)."""
        return await self.lane().generate(prompt, max_tokens, sampling, stop, seed, media=media)

    # ------------------------------------------------------------------ picking and moving
    def lane(self) -> PoolLane:
        """One live, non-suspect child for one question, round robin over questions (module docstring)."""
        count = len(self._lanes)
        if not count:
            raise BackendError(NO_LIVE)
        for step in range(count):
            index = (self._next + step) % count
            entry = self._lanes[index]
            if entry.suspect or not entry.alive():
                continue
            self._next = (index + 1) % count
            return PoolLane(self, index)
        raise BackendError(NO_LIVE)

    async def _call(self, lane: PoolLane, method: str, *args, **kwargs):
        """One primitive over the bounded move chain (module docstring)."""
        count = len(self._lanes)
        first = lane._index
        last = "no attempt"
        tried = False
        counted = False
        for step in range(count):
            index = (first + step) % count
            entry = self._lanes[index]
            if entry.suspect or not entry.alive():
                continue
            tried = True
            try:
                result = await getattr(entry.backend, method)(*args, **kwargs)
            except BackendRequestError:
                raise                                    # 422: another child would refuse it identically
            except BackendError as exc:
                entry.suspect = True
                last = f"port {entry.handle.port}: {exc}"
                if not counted:                          # this call moved off the child it was pinned to
                    counted = True
                    self.lane_moves += 1
                continue
            if index != first and not counted:
                counted = True
                self.lane_moves += 1
            lane._index = index                          # the question stays pinned to the new child
            return result
        if not tried:
            raise BackendError(NO_LIVE)
        raise BackendError(f"every live child failed the call: {last}")

    # ------------------------------------------------------------------ status and description
    @property
    def children(self):
        """The runner's children, in port order (the ``/pool/status`` contract)."""
        return self.runner.handles()

    @property
    def growth_stopped(self) -> str | None:
        return self.runner.growth_stopped

    def vram_free_mb(self) -> int:
        return self.runner.vram_free_mb()

    def status(self) -> dict:
        """The ``/pool/status`` document (§9)."""
        return status_module.pool_status(self)

    def describe(self) -> dict:
        """``/health``'s engine block: the pool keys plus the lane fields (prompt attention, bidirectional mode, image
        prompt), since ``/health`` prints it verbatim."""
        lane = self._lanes[0].backend if self._lanes else None
        described = {"name": self.name, "size": len(self._lanes),
                     "live": sum(1 for entry in self._lanes if entry.alive() and not entry.suspect),
                     "quant": self.config.quant, "ctx": self.config.ctx, "mode": self.config.bidir,
                     "context_length": self.context_length, "images": self.reads_images}
        if lane is not None:
            lane_desc = lane.describe()
            for key in ("prompt_attention", "bidir_mode", "image_prompt"):
                if key in lane_desc:
                    described[key] = lane_desc[key]
        return described
