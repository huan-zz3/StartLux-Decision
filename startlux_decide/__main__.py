"""The ``python -m startlux_decide`` form of the CLI documented in docs/llamacpp_pool.md and docs/engines.md.

It runs exactly the commands of the ``startlux-decide`` console script by calling ``cli.main``; the two entry points
must not diverge, so this module owns no parser and no argument handling of its own.
"""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
