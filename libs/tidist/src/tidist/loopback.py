"""Run a program on R loopback-connected ranks on this machine.

::

    python -m tidist.loopback -n 2 [--timeout SECONDS] <module | script.py> [args ...]

Each rank runs the module (as with ``python -m``) or the script as ``__main__`` with
``sys.argv`` set to the target and its arguments, and the launcher environment of a
torch-style launch (``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``). ``tidist.init()`` inside the
program returns the loopback context. Taichi is not initialized by the launcher; the program
does that itself. This is the multi-rank path for machines without an MPI or a GPU, such as
macOS development machines.

The exit status is 0 when every rank finishes (a ``SystemExit`` with status 0 or ``None``
counts as finishing), and 1 otherwise, with every rank's traceback on stderr.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from typing import Any

from .testing import RankFailure, run_ranks


def run_target(ctx: Any, target: str, argv: list[str]) -> None:
    """Run ``target`` as ``__main__`` in this rank (module name or script path)."""
    sys.argv = [target, *argv]
    try:
        if target.endswith(".py") or os.path.isfile(target):
            runpy.run_path(target, run_name="__main__")
        else:
            runpy.run_module(target, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tidist.loopback",
        description="Run a program on N ranks connected by the loopback transport.",
    )
    parser.add_argument("-n", "--ranks", type=int, required=True, help="number of ranks")
    parser.add_argument(
        "--timeout", type=float, default=None, help="wall-time limit in seconds (default: none)"
    )
    parser.add_argument("target", help="module name (as for python -m) or script path")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments for the target")
    ns = parser.parse_args(argv)
    if ns.ranks < 1:
        parser.error("-n must be at least 1")
    try:
        run_ranks(ns.ranks, run_target, ns.target, ns.args, timeout=ns.timeout, init_taichi=False)
    except RankFailure as exc:
        print(f"tidist.loopback: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
