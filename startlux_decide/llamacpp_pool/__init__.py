"""The llama.cpp process pool: serve one Instant folder from N ``llama-server`` children on one GPU.

The business process is the parent and the only thing an operator starts: it reads ``.env``, derives the children's
argv from it, starts and supervises them, routes every question to one live child, and stops every child it started on
exit. There is no separate launcher command and nothing else reads ``.env`` (docs/llamacpp_pool.md §1, §5).

``PoolConfig`` (``config.py``) is the validated configuration; ``LlamaCppPool`` (``backend.py``) is the ``Backend`` over
the children. The other modules are seams: ``plan.py`` (growth and argv, pure), ``runner.py`` (processes, readiness,
restarts, probes) and ``status.py`` (the ``/pool/status`` dict).
"""
from __future__ import annotations

from .backend import LlamaCppPool
from .config import ConfigError, PoolConfig

__all__ = ["ConfigError", "LlamaCppPool", "PoolConfig"]
