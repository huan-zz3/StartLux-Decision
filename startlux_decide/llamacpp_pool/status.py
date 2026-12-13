"""The dict behind ``GET /pool/status``: one read-only view of the pool, pure over the pool's attributes.

Unlike ``/health`` this endpoint is not public when API keys are configured (ports, PIDs and VRAM are exactly the engine
details ``/health`` hides), but the shape is fixed here so the pool and the runner cannot drift apart:

``quant``, ``ctx``       the served quantisation label and context (from ``PoolConfig``);
``size``, ``live``       the started process count and how many are usable now; a child that failed to start never
                         counts, a child that is restarting or failed still does (the pool did start it). ``live``
                         is the set ``lane()`` picks from: a child that is alive **and** not *suspect* — a lane
                         call failed on it and it has not passed a probe yet (§3);
``growth_stopped``       why growth stopped (``"vram"``, ``"start failed"``, ``"port busy"``) or ``None``;
``vram_free_mb``         one ``nvidia-smi`` call per status request, delegated to the pool; per-child numbers are not
                         re-measured (they were measured once at growth);
``lane_moves``           moved **calls**, not questions: a knock-out group that hits a dying child can move several
                         calls of one question;
``max_compute``          the cap on children computing at once (``LLAMACPP_MAX_COMPUTE``), from ``PoolConfig``;
``processes``            per child ``port``, ``pid``, ``state`` (``live``/``restarting``/``failed``), ``suspect``
                         (the routing fact behind a lowered ``live``, so a wedge is diagnosable and not just a
                         smaller count), ``restarts`` and ``uptime_s`` (0 unless the child is live).

``suspect`` stays out of ``state`` on purpose: ``state`` is the runner's fact about the process (a suspect child that
later exits must still become ``restarting``/``failed``), while suspect is the pool's fact about routing. Folding it
in would make a fourth state that cannot also say what the process is doing.

There is no ``planned`` size: growth is adaptive, so the fields are the started size and the reason it stopped. The
function never starts, probes or restarts anything; it only reads attributes, so ``/pool/status`` cannot change the
pool's health by observing it.
"""
from __future__ import annotations


def pool_status(pool) -> dict:
    """The §9 status document of `pool` (module docstring for the contract).

    The pool (or the runner, which exposes the same attributes) must provide ``config``, ``children`` (a sequence of
    child entries in port order), ``lane_moves``, ``growth_stopped`` and a ``vram_free_mb()`` callable.
    """
    children = list(pool.children)
    return {
        "quant": pool.config.quant,
        "ctx": pool.config.ctx,
        "size": len(children),
        "live": sum(1 for child in children
                    if child.state == "live" and not getattr(child, "suspect", False)),
        "growth_stopped": pool.growth_stopped,
        "vram_free_mb": pool.vram_free_mb(),
        "lane_moves": pool.lane_moves,
        "max_compute": pool.config.max_compute,
        "processes": [{"port": child.port, "pid": child.pid, "state": child.state,
                       "suspect": bool(getattr(child, "suspect", False)),
                       "restarts": child.restarts, "uptime_s": child.uptime_s} for child in children],
    }
